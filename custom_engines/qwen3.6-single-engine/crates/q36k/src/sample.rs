// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sampling: per-request sampling state, penalties, temperature, top-k / top-p, sampling, MTP rejection verification
//! (one-hot or sampled drafts), MTP draft sampling and greedy argmax for draft rows.
//!
//! Kernels:
//! - family `sample/select.rs`: cubin `sample` (`csrc/sample/sample.cu`): [`verify`], [`draft`]
//! - family `sample.rs`: cubin `sample` (`csrc/sample/sample.cu`): [`slot_init`], [`argmax`]
//!
//! Derived from CentML vLLM d48687fdee (Apache-2.0): the semantics of `sample/select.rs`.
//!
//! Numerics: semantics follow CentML vLLM d48687fdee (v1/worker/gpu/spec_decode/fused_rejection.py,
//! sample/penalties.py, sample/gumbel.py). Per logits row, in order:
//! 1. repetition penalty r (if r != 1): tokens in prompt OR output: l *= (l > 0 ? 1/r : r)
//! 2. presence penalty p: tokens in output: l -= p ("output" = committed output tokens of the request plus the draft
//!    tokens d_1..d_j fed before row j)
//! 3. temperature T (skipped for T in {0, 1}): l /= T
//! 4. top-k: keep exactly k by (value desc, token id asc); then top-p over the renormalized top-k set: keep the
//!    shortest prefix (same order) whose cumulative probability reaches top_p (at least one token).
//! 5. T == 0: argmax (ties -> lowest id); top-k / top-p / RNG unused. T > 0: sample from softmax over the survivors.
//!
//! Verification of drafts d_1..d_n against rows 0..n (row j verifies d_{j+1}, row n is the bonus row). Draft d_{j+1}
//! comes with its law q_{j+1}: one-hot at the draft (greedy drafts, default) or a sparse record written by [`draft`]
//! (sampled drafts, see [`DraftQ`]).
//! - T == 0: accept d_{j+1} iff argmax_j == d_{j+1}.
//! - T > 0, top-k on (1 <= top_k < vocab), or top_p <= 0 (keeps the argmax token, as top_k = 1): accept iff
//!   log p_j(d_{j+1}) - log q_{j+1}(d_{j+1}) > log u_j, u_j = Philox(seed, pos_j) (Triton tl.rand, bit-exact; one-hot
//!   q: log q = 0), i.e. with probability min(1, p/q). Stop at the first rejection (or invalid draft < 0). At a
//!   rejection, sample from the residual normalize(max(0, p_j - q_{j+1})) (one-hot q: the survivors minus the rejected
//!   draft); after n accepts sample the bonus token from row n. Sampling is Gumbel-max with noise murmur3(seed, pos,
//!   token id) (vLLM gumbel.py fp32 path) over the processed logits, plus log(1 - q/p) for residual tokens in the
//!   support of q; ties -> lowest id.
//! - T > 0, no top-k (top-p only, or full vocab): every row j draws its own sample x_j ~ p_j; accept d_{j+1} iff
//!   x_j == d_{j+1}; the first rejected row (or the bonus row) emits x_j. This is the same law as above for one-hot q
//!   with a different random stream; it is exact for any draft drawn independently of the target's randomness, so
//!   these rows ignore q ([`draft`] gives them argmax drafts). x_j: inverse-CDF proposals from the full softmax
//!   (Philox(seed, pos_j, stream)), the first one inside the top-p set is taken (exact rejection sampling; rare
//!   further rounds propose from the tokens above the highest rejected proposal).
//!
//! Output = accepted drafts + 1 token; pos_j = position of row j's input token. The output distribution equals
//! non-speculative sampling.
//!
//! Draft sampling ([`draft`], one MTP pass producing d_{i+1} for the row that will verify it at pos_i): the request's
//! transform (penalties counting d_1..d_i as output, temperature, top-k capped at [`DRAFT_TOP_K`], top-p over that
//! set) on the MTP logits, then Gumbel-max with noise murmur3(seed ^ [`DRAFT_SALT`], pos_i, token id), independent of
//! the verifier's u_j and Gumbel noise. T == 0 or no top-k: argmax of the penalized logits, one-hot q.
//!
//! Determinism: for fixed inputs the results are bitwise reproducible (no float atomics), independent of batch
//! composition, since every random draw is keyed by (seed, position, token id) or (seed, position, stream).
//! Unsupported: frequency penalty, min_p, logit bias, bad words, logprobs.
//!
//! Layouts: the sampling state ([`State`]) and the draft laws ([`DraftQ`]) each live in one caller-allocated device
//! buffer of [`state_bytes`] / [`draft_q_bytes`] (256-byte aligned), viewed with [`State::view`] / [`DraftQ::view`];
//! token ids are i32, logits bf16 rows. Output-token history (in the state): two bitmaps per slot over the vocab, word
//! w bit b <-> token 32*w + b (vLLM prompt_bin_mask packing). `prompt_bits` = tokens of the request's prompt
//! (repetition penalty only), `output_bits` = tokens the request committed (presence + repetition). [`verify`] sets
//! output bits of every committed token at the end of the step; [`slot_init`] (re)initializes a slot. Draft tokens
//! are counted in-kernel per row and never enter the bitmap until committed.
//!
//! Signatures: `num_reqs`, `num_rows`, `max_rows_per_req`, `vocab`.
//!
//! Graph capture: Every operation is CUDA-graph capturable; none allocates or synchronizes. [`State::view`],
//! [`DraftQ::view`] and the `*_bytes` size functions are host only.

pub(crate) mod select;

pub use select::{draft, draft_workspace_bytes, verify, verify_workspace_bytes, DraftArgs, VerifyArgs};

use crate::common::{ensure, ld_ok, ld_ok_msg};
use crate::cubins::k::sample;
use crate::cubins::FuncAttr;
use crate::launch::{dim1, launch, LaunchConfig, Launches};
use crate::{div_up, round_up, DevPtr, Error, Result, Stream};

// ---- Fixed dimensions and bounds ------------------------------------------------------------------------------------

/// Most rows of one request in [`verify`]: 1 + its drafts (device: `Q36K_SAMPLE_MAX_ROWS_PER_REQ`).
pub const MAX_ROWS_PER_REQ: i64 = 16;
/// top_k in [1, 256]: group-max candidate path (default parameters) (device: `Q36K_SAMPLE_FAST_TOP_K`).
pub const FAST_TOP_K: i64 = 256;
/// top_k in [1, 4096]: exact compact survivors (sub-block maxima, id-order ties); larger top_k: full-row histogram
/// cut (device: `Q36K_SAMPLE_EXACT_TOP_K`).
pub const EXACT_TOP_K: i64 = 4096;
/// Support cap of a sampled draft's law q (top-k of the draft transform) (device: `Q36K_SAMPLE_DRAFT_TOP_K`).
pub const DRAFT_TOP_K: i64 = 32;
/// Draft noise seed = request seed ^ salt (device: `Q36K_SAMPLE_DRAFT_SALT`).
pub const DRAFT_SALT: u64 = 0x5DEECE66DA3B9F27;
/// Largest vocabulary (logits row width) (device: `kMaxVocab`).
pub const MAX_VOCAB: i64 = 1 << 18;
/// Most requests of a [`verify`], rows of a [`draft`] or [`argmax`], slots of a [`slot_init`] (one CTA row per item,
/// in a grid dimension of at most 65535) (host only).
pub const MAX_BATCH: i64 = 65535;

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Per-slot persistent sampling state (device SoA), indexed by slot (the engine's GDN state slot). Memory: one buffer
/// of [`state_bytes`]; the view is [`State::view`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// f32 [num_slots]; <= 0: greedy.
    pub temperature: DevPtr,
    /// i32 [num_slots]; <= 0 or >= vocab: off.
    pub top_k: DevPtr,
    /// f32 [num_slots]; >= 1: off.
    pub top_p: DevPtr,
    /// f32 [num_slots]; 0: off.
    pub presence_penalty: DevPtr,
    /// f32 [num_slots]; 1: off.
    pub repetition_penalty: DevPtr,
    /// u64 [num_slots].
    pub seed: DevPtr,
    /// u32 [num_slots][bits_stride].
    pub prompt_bits: DevPtr,
    /// u32 [num_slots][bits_stride].
    pub output_bits: DevPtr,
    /// u32 words per slot (ceil(vocab / 32) rounded up to 4).
    pub bits_stride: i64,
    pub num_slots: i64,
    pub vocab: i64,
}

/// Bytes of the [`State`] buffer of `num_slots` slots (0 unless both are positive).
pub fn state_bytes(num_slots: i64, vocab: i64) -> usize {
    if num_slots <= 0 || vocab <= 0 {
        return 0;
    }
    let stride = div_up(vocab, 128) * 4;
    5 * aligned_bytes(num_slots * 4) + aligned_bytes(num_slots * 8) + 2 * aligned_bytes(num_slots * stride * 4)
}

impl State {
    /// The state view of `buf` (256-byte aligned, at least [`state_bytes`]). Host only: no CUDA call, no access to
    /// `buf`.
    pub fn view(buf: DevPtr, num_slots: i64, vocab: i64) -> Result<State> {
        const OP: &str = "sample::State::view";
        ensure!(
            num_slots > 0 && vocab > 0 && vocab <= MAX_VOCAB,
            Error::invalid_arg(OP, format!("num_slots > 0, vocab in 1..={MAX_VOCAB}"))
        );
        ensure!(
            !buf.is_null() && buf.is_aligned(BUFFER_ALIGN),
            Error::invalid_arg(OP, "256-byte aligned buf")
        );
        let mut p = buf;
        let stride = div_up(vocab, 128) * 4;
        let mut take = |bytes: i64| {
            let at = p;
            p = p.add(aligned_bytes(bytes));
            at
        };
        Ok(State {
            temperature: take(num_slots * 4),
            top_k: take(num_slots * 4),
            top_p: take(num_slots * 4),
            presence_penalty: take(num_slots * 4),
            repetition_penalty: take(num_slots * 4),
            seed: take(num_slots * 8),
            prompt_bits: take(num_slots * stride * 4),
            output_bits: take(num_slots * stride * 4),
            bits_stride: stride,
            num_slots,
            vocab,
        })
    }
}

/// Parameters of one slot for [`slot_init`] (passed as a device array).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SlotParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    /// 0.
    pub reserved: u32,
    /// vLLM: request seed, or a random 64-bit value for unseeded requests.
    pub seed: u64,
}

/// Laws of the device-resident MTP drafts (device SoA), indexed by (slot, j), j < max_drafts: the law q_{j+1} of the
/// draft d_{j+1} the slot's next verify checks with row j. n = 0: one-hot at the draft (greedy drafts); 0 < n <=
/// [`DRAFT_TOP_K`]: q(id[i]) = exp(logq[i]), i < n, q = 0 elsewhere. Written only by [`draft`], in the same step as
/// the drafts themselves. Memory: one zeroed buffer of [`draft_q_bytes`] (all one-hot); the view is
/// [`DraftQ::view`]. Operations take `Option<DraftQ>`: None = every draft one-hot.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftQ {
    /// i32 [num_slots][max_drafts].
    pub n: DevPtr,
    /// i32 [num_slots][max_drafts][DRAFT_TOP_K].
    pub id: DevPtr,
    /// f32 [num_slots][max_drafts][DRAFT_TOP_K].
    pub logq: DevPtr,
    pub max_drafts: i64,
    pub num_slots: i64,
}

/// Bytes of the [`DraftQ`] buffer (0 unless both are positive).
pub fn draft_q_bytes(num_slots: i64, max_drafts: i64) -> usize {
    if num_slots <= 0 || max_drafts <= 0 {
        return 0;
    }
    let recs = num_slots * max_drafts;
    aligned_bytes(recs * 4) + 2 * aligned_bytes(recs * DRAFT_TOP_K * 4)
}

impl DraftQ {
    /// The view of `buf` (256-byte aligned, at least [`draft_q_bytes`]); `max_drafts` below [`MAX_ROWS_PER_REQ`].
    /// Host only: no CUDA call, no access to `buf`.
    pub fn view(buf: DevPtr, num_slots: i64, max_drafts: i64) -> Result<DraftQ> {
        const OP: &str = "sample::DraftQ::view";
        ensure!(
            num_slots > 0 && max_drafts > 0 && max_drafts < MAX_ROWS_PER_REQ,
            Error::invalid_arg(OP, format!("num_slots > 0, max_drafts in 1..{MAX_ROWS_PER_REQ}"))
        );
        ensure!(
            !buf.is_null() && buf.is_aligned(BUFFER_ALIGN),
            Error::invalid_arg(OP, "256-byte aligned buf")
        );
        let recs = num_slots * max_drafts;
        let n = buf;
        let id = n.add(aligned_bytes(recs * 4));
        let logq = id.add(aligned_bytes(recs * DRAFT_TOP_K * 4));
        Ok(DraftQ {
            n,
            id,
            logq,
            max_drafts,
            num_slots,
        })
    }

    /// A view [`DraftQ::view`] could have made (operations take `None` for one-hot drafts).
    fn is_valid(&self) -> bool {
        !self.n.is_null()
            && !self.id.is_null()
            && !self.logq.is_null()
            && self.max_drafts >= 1
            && self.max_drafts < MAX_ROWS_PER_REQ
            && self.num_slots >= 1
    }
}

/// Token lists of the slots of one [`slot_init`]: list i = `ids[cu[i] .. cu[i+1])` (device i32 arrays, `cu` has
/// `num_inits + 1` entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenLists {
    pub cu: DevPtr,
    pub ids: DevPtr,
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Tokens per prep / argmax_slice warp (device: `kSlice`).
pub(crate) const SLICE_TOKENS: i64 = 1024;
/// argmax_slice_kernel threads (device: `kPrepThreads`).
pub(crate) const ARGMAX_SLICE_THREADS: u32 = 256;
/// argmax_merge_kernel threads (device: `kArgmaxMergeThreads`).
pub(crate) const ARGMAX_MERGE_THREADS: u32 = 256;
/// slot_init_kernel threads (host only: the kernel strides by blockDim).
const SLOT_INIT_THREADS: u32 = 256;
/// slot_bits_kernel threads (host only: the kernel strides by blockDim).
const SLOT_BITS_THREADS: u32 = 256;
/// Alignment of every sub-buffer of the state, draft-law and workspace buffers (host only: a host layout choice).
const BUFFER_ALIGN: usize = 256;

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Pushes the function attributes of this area's kernels (applied once per kernel and device at load,
/// cubins::func_attrs).
pub(crate) fn func_attrs(out: &mut Vec<FuncAttr>) {
    select::func_attrs(out);
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// `n` bytes rounded up to [`BUFFER_ALIGN`].
fn aligned_bytes(n: i64) -> usize {
    round_up(n, BUFFER_ALIGN as i64) as usize
}

/// `static_cast<int>(div_up(a, b))`: the kernels' i32 counts (not [`div_up`], whose i64 result it truncates).
fn cdiv(a: i64, b: i64) -> i32 {
    div_up(a, b) as i32
}

/// `vocab` of [`verify`], [`draft`] and [`argmax`]: a multiple of 8 in `8..=MAX_VOCAB`.
fn vocab_ok(vocab: i64) -> bool {
    vocab > 0 && vocab % 8 == 0 && vocab <= MAX_VOCAB
}

fn bad_dims(op: &'static str, rows: &str) -> Error {
    Error::invalid_arg(
        op,
        format!("{rows} in 0..={MAX_BATCH}, vocab a multiple of 8 in 8..={MAX_VOCAB}"),
    )
}

/// The logits of [`verify`], [`draft`] and [`argmax`]: `[num_rows, vocab]` bf16, row stride `ld_logits` (a multiple of
/// 8, `>= vocab` for several rows), 16-byte aligned.
fn check_logits(op: &'static str, logits: DevPtr, ld_logits: i64, num_rows: i64, vocab: i64) -> Result<()> {
    let width = if num_rows > 1 { vocab } else { 0 };
    ensure!(
        ld_ok(ld_logits, width, 8),
        Error::invalid_arg(op, format!("{} (several rows)", ld_ok_msg("ld_logits", "vocab", 8)))
    );
    ensure!(logits.is_aligned(16), Error::invalid_arg(op, "logits 16-byte aligned"));
    Ok(())
}

/// The workspace of [`verify`], [`draft`] and [`argmax`]: present, at least `need` bytes, 256-byte aligned.
fn check_workspace(op: &'static str, workspace: DevPtr, workspace_bytes: usize, need: usize) -> Result<()> {
    ensure!(
        !workspace.is_null() && workspace_bytes >= need && workspace.is_aligned(BUFFER_ALIGN),
        Error::workspace(
            op,
            format!("{need} bytes needed at a 256-byte aligned address, {workspace_bytes} given")
        )
    );
    Ok(())
}

/// (Re)initialize `num_inits` slots: `params[i]` ([`SlotParams`]) -> slot `slots[i]`; `prompt_bits` = the tokens of
/// prompt list i, `output_bits` = the tokens of output list i (already generated tokens on resume); None: no tokens.
/// Ids must be in `0..vocab`.
///
/// # Shapes
/// - `params`: `[num_inits]` [`SlotParams`], non-null
/// - `prompt`, `output`: `cu` `[num_inits + 1]` i32, `ids` `[cu[num_inits]]` i32
/// - `slots`: `[num_inits]` i32, non-null
/// - `state`: `bits_stride` a multiple of 4, `bits_stride * 32 >= vocab`
/// - `num_inits` in `0..=`[`MAX_BATCH`]
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
/// `state` is a view of a live state buffer of that context.
pub unsafe fn slot_init(
    state: State,
    params: DevPtr,
    prompt: Option<TokenLists>,
    output: Option<TokenLists>,
    slots: DevPtr,
    num_inits: i64,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "sample::slot_init";
    ensure!(
        (0..=MAX_BATCH).contains(&num_inits),
        Error::invalid_arg(OP, format!("num_inits in 0..={MAX_BATCH}"))
    );
    if num_inits == 0 {
        return Ok(());
    }
    ensure!(
        !slots.is_null() && !params.is_null() && state.bits_stride % 4 == 0 && state.bits_stride * 32 >= state.vocab,
        Error::invalid_arg(OP, "slots, params, state bits_stride")
    );
    let (cu_prompt, prompt_ids) = prompt.map_or((DevPtr::NULL, DevPtr::NULL), |t| (t.cu, t.ids));
    let (cu_output, output_ids) = output.map_or((DevPtr::NULL, DevPtr::NULL), |t| (t.cu, t.ids));
    let mut l = Launches::default();
    let cfg = LaunchConfig::pdl(dim1(num_inits as u32), dim1(SLOT_INIT_THREADS), 0, stream);
    l.add(launch!(sample::SLOT_INIT_KERNEL, &cfg; state, slots, params));
    if !cu_prompt.is_null() || !cu_output.is_null() {
        let cfg = LaunchConfig::pdl([num_inits as u32, 2, 16], dim1(SLOT_BITS_THREADS), 0, stream);
        l.add(launch!(
            sample::SLOT_BITS_KERNEL,
            &cfg;
            state, slots, cu_prompt, prompt_ids, cu_output, output_ids
        ));
    }
    l.result(OP)
}

/// Workspace bytes for the shapes of [`argmax`] (0 for invalid sizes).
pub fn argmax_workspace_bytes(num_rows: i64, vocab: i64) -> usize {
    if num_rows < 0 || vocab <= 0 {
        return 0;
    }
    2 * aligned_bytes(num_rows * i64::from(cdiv(vocab, SLICE_TOKENS)) * 4)
}

/// Greedy argmax per row (MTP draft rows; no penalties) over logit columns `0..vocab`, ties -> lowest column;
/// `out[i]` = token id of the winning column c: c if c < split, else split_base + (c - split) (a vocabulary subset
/// laid out as ids `0..split` then ids `split_base..split_base + vocab - split`; split >= vocab: c). Requires
/// split_base >= split, so the column order is the id order.
///
/// # Shapes
/// - `out`: `[num_rows]` i32
/// - `logits`: `[num_rows, vocab]` bf16, row stride `ld_logits` (a multiple of 8, `>= vocab` when `num_rows > 1`),
///   16-byte aligned
/// - `workspace`: `[workspace_bytes]` u8, 256-byte aligned, at least [`argmax_workspace_bytes`]
/// - `num_rows` in `0..=`[`MAX_BATCH`]; `vocab` a multiple of 8 in `8..=`[`MAX_VOCAB`]; `split >= 0`; when
///   `split < vocab`: `split_base >= split` and `split_base + vocab - split <= i32::MAX`
///
/// # Safety
/// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
/// context, and `stream` is a valid stream of that context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn argmax(
    out: DevPtr,
    logits: DevPtr,
    ld_logits: i64,
    num_rows: i64,
    vocab: i64,
    split: i64,
    split_base: i64,
    workspace: DevPtr,
    workspace_bytes: usize,
    stream: Stream,
) -> Result<()> {
    const OP: &str = "sample::argmax";
    ensure!(
        (0..=MAX_BATCH).contains(&num_rows) && vocab_ok(vocab),
        bad_dims(OP, "num_rows")
    );
    ensure!(
        split >= 0 && (split >= vocab || (split_base >= split && split_base + (vocab - split) <= i64::from(i32::MAX))),
        Error::invalid_arg(OP, "split >= 0, split_base >= split, ids < 2^31")
    );
    let split = split.min(vocab);
    if num_rows == 0 {
        return Ok(());
    }
    check_logits(OP, logits, ld_logits, num_rows, vocab)?;
    check_workspace(OP, workspace, workspace_bytes, argmax_workspace_bytes(num_rows, vocab))?;
    let num_slices = cdiv(vocab, SLICE_TOKENS);
    let wmax = workspace;
    let warg = workspace.add(aligned_bytes(num_rows * i64::from(num_slices) * 4));
    let (vocab_i32, split_i32, split_base_i32) = (vocab as i32, split as i32, split_base as i32);
    let slice_grid = [
        cdiv(vocab, i64::from(ARGMAX_SLICE_THREADS / 32) * SLICE_TOKENS) as u32,
        num_rows as u32,
        1,
    ];
    let mut l = Launches::default();
    let cfg = LaunchConfig::pdl(slice_grid, dim1(ARGMAX_SLICE_THREADS), 0, stream);
    l.add(launch!(
        sample::ARGMAX_SLICE_KERNEL,
        &cfg;
        logits, ld_logits, vocab_i32, num_slices, wmax, warg
    ));
    let cfg = LaunchConfig::pdl(dim1(num_rows as u32), dim1(ARGMAX_MERGE_THREADS), 0, stream);
    l.add(launch!(
        sample::ARGMAX_MERGE_KERNEL,
        &cfg;
        wmax, warg, num_slices, split_i32, split_base_i32, out
    ));
    l.result(OP)
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const BUF: DevPtr = DevPtr::new(1 << 30);

    #[test]
    fn state_view_spans_state_bytes() {
        for (num_slots, vocab) in [(1, 8), (3, 248_320), (160, MAX_VOCAB)] {
            let state = State::view(BUF, num_slots, vocab).unwrap();
            let end = state.output_bits.add(aligned_bytes(num_slots * state.bits_stride * 4));
            assert_eq!((end.addr() - BUF.addr()) as usize, state_bytes(num_slots, vocab));
            assert!(state.bits_stride % 4 == 0 && state.bits_stride * 32 >= vocab);
        }
        assert!(State::view(BUF, 1, MAX_VOCAB + 8).is_err());
        assert!(State::view(BUF.add(128), 1, 8).is_err());
    }

    #[test]
    fn draft_q_view_spans_draft_q_bytes() {
        for (num_slots, max_drafts) in [(1, 1), (160, 4), (7, MAX_ROWS_PER_REQ - 1)] {
            let draft_q = DraftQ::view(BUF, num_slots, max_drafts).unwrap();
            assert!(draft_q.is_valid());
            let end = draft_q
                .logq
                .add(aligned_bytes(num_slots * max_drafts * DRAFT_TOP_K * 4));
            assert_eq!((end.addr() - BUF.addr()) as usize, draft_q_bytes(num_slots, max_drafts));
        }
        assert!(DraftQ::view(BUF, 1, MAX_ROWS_PER_REQ).is_err());
    }

    #[test]
    fn argmax_workspace_holds_two_slice_arrays() {
        assert_eq!(argmax_workspace_bytes(0, 8), 0);
        assert_eq!(
            argmax_workspace_bytes(3, 248_320),
            2 * (3 * 243 * 4_usize).next_multiple_of(256)
        );
        assert_eq!(argmax_workspace_bytes(-1, 8), 0);
    }
}
