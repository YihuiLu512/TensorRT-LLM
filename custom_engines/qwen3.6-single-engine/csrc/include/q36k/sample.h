#pragma once
// Types and limits of the sampling kernels (csrc/sample/sample.cu, launched by crates/q36k/src/sample.rs and
// sample/select.rs): per-request sampling state, penalties, temperature, top-k/top-p, sampling, MTP rejection
// verification (one-hot or sampled drafts), MTP draft sampling, and greedy argmax for draft rows.
//
// Semantics follow CentML vLLM d48687fdee (notes/model-and-recipe.md §2.10;
// v1/worker/gpu/spec_decode/fused_rejection.py, sample/penalties.py, sample/gumbel.py).
//
// Per logits row, in order (notes/model-and-recipe.md §2.10):
//   1. repetition penalty r (if r != 1): tokens in prompt OR output: l *= (l > 0 ? 1/r : r)
//   2. presence penalty p:               tokens in output:           l -= p
//      "output" = committed output tokens of the request plus the draft tokens d_1..d_j fed before row j.
//   3. temperature T (skipped for T in {0, 1}): l /= T
//   4. top-k: keep exactly k by (value desc, token id asc); then top-p over the renormalized top-k set: keep the
//      shortest prefix (same order) whose cumulative probability reaches top_p (at least one token).
//   5. T == 0: argmax (ties -> lowest id); top-k/top-p/RNG unused. T > 0: sample from softmax over the survivors.
// Verification of drafts d_1..d_n against rows 0..n (row j verifies d_{j+1}, row n is the bonus row). Draft
// d_{j+1} comes with its law q_{j+1}: one-hot at the draft (greedy drafts, default) or a sparse record written by the
// draft sampling pass (sampled drafts, see q36k_sample_draft_q).
//   T == 0: accept d_{j+1} iff argmax_j == d_{j+1}.
//   T > 0, top-k on (1 <= top_k < vocab), or top_p <= 0 (keeps the argmax token, as top_k = 1):
//          accept iff log p_j(d_{j+1}) - log q_{j+1}(d_{j+1}) > log u_j, u_j = Philox(seed, pos_j) (Triton tl.rand,
//          bit-exact; one-hot q: log q = 0), i.e. with probability min(1, p/q). Stop at the first rejection (or
//          invalid draft < 0). At a rejection, sample from the residual normalize(max(0, p_j - q_{j+1})) (one-hot q:
//          the survivors minus the rejected draft); after n accepts sample the bonus token from row n. Sampling is
//          Gumbel-max with noise murmur3(seed, pos, token id) (vLLM gumbel.py fp32 path) over the processed logits,
//          plus log(1 - q/p) for residual tokens in the support of q; ties -> lowest id.
//   T > 0, no top-k (top-p only, or full vocab): every row j draws its own sample x_j ~ p_j; accept d_{j+1} iff
//          x_j == d_{j+1}; the first rejected row (or the bonus row) emits x_j. This is the same law as above for
//          one-hot q (accept with probability p_j(d), else a draw from p_j without d, renormalized) with a different
//          random stream; it is exact for any draft drawn independently of the target's randomness, so these rows
//          ignore q (the draft sampling pass gives them argmax drafts).
//          x_j: inverse-CDF proposals from the full softmax (Philox(seed, pos_j, stream)), the first one inside the
//          top-p set is taken (exact rejection sampling; rare further rounds propose from the tokens above the
//          highest rejected proposal).
//   Output = accepted drafts + 1 token. pos_j = position of row j's input token. The output distribution equals
//   non-speculative sampling.
// Draft sampling (one MTP pass producing d_{i+1} for the row that will verify it at pos_i):
//   the request's transform (penalties counting d_1..d_i as output, temperature, top-k capped at
//   Q36K_SAMPLE_DRAFT_TOP_K, top-p over that set) on the MTP logits, then Gumbel-max with noise
//   murmur3(seed ^ Q36K_SAMPLE_DRAFT_SALT, pos_i, token id), independent of the verifier's u_j and Gumbel noise.
//   T == 0 or no top-k: argmax of the penalized logits, one-hot q.
// Unsupported (not in the engine API): frequency penalty, min_p, logit bias, bad words, logprobs.
//
// Output-token history (device): two bitmaps per slot over the vocab, word w bit b <-> token 32*w + b
// (same packing as vLLM prompt_bin_mask). prompt_bits = tokens of the request's prompt (repetition penalty only),
// output_bits = tokens the request committed (presence + repetition). Presence/repetition only test membership,
// so counts are not needed: 2 x 31 KiB per slot at vocab 248320 (vLLM keeps int32 counts, 993 KiB per slot).
// The verify pass sets output bits of every committed token at the end of the step; the slot init kernels
// (re)initialize a slot. Draft tokens are counted in-kernel per row and never enter the bitmap until committed.
//
// Determinism: for fixed inputs the results are bitwise reproducible (no float atomics), independent of batch
// composition, since every random draw is keyed by (seed, position, token id) or (seed, position, stream).
#include <stdint.h>

#define Q36K_SAMPLE_MAX_ROWS_PER_REQ 16  // 1 + max drafts per request
#define Q36K_SAMPLE_FAST_TOP_K 256       // top_k in [1, 256]: group-max candidate path (default parameters)
#define Q36K_SAMPLE_EXACT_TOP_K \
  4096                              // top_k in [1, 4096]: exact compact survivors (sub-block maxima, id-order
                                    // ties); larger top_k: full-row histogram cut
#define Q36K_SAMPLE_DRAFT_TOP_K 32  // support cap of a sampled draft's law q (top-k of the draft transform)
#define Q36K_SAMPLE_DRAFT_SALT 0x5DEECE66DA3B9F27ull  // draft noise seed = request seed ^ salt

// Per-slot persistent state (device SoA), indexed by slot (EngineCore: slot = GDN state slot).
typedef struct {
  float* temperature;         // [num_slots] <= 0: greedy
  int32_t* top_k;             // [num_slots] <= 0 or >= vocab: off
  float* top_p;               // [num_slots] >= 1: off
  float* presence_penalty;    // [num_slots] 0: off
  float* repetition_penalty;  // [num_slots] 1: off
  uint64_t* seed;             // [num_slots]
  uint32_t* prompt_bits;      // [num_slots][bits_stride]
  uint32_t* output_bits;      // [num_slots][bits_stride]
  int64_t bits_stride;        // uint32 words per slot (ceil(vocab / 32) rounded up to 4)
  int64_t num_slots;
  int64_t vocab;
} q36k_sample_state;

// Host-side parameter record of the slot init (passed as a device array).
typedef struct {
  float temperature;
  int32_t top_k;
  float top_p;
  float presence_penalty;
  float repetition_penalty;
  uint32_t reserved;  // 0
  uint64_t seed;      // vLLM: request seed, or a random 64-bit value for unseeded requests
} q36k_sample_slot_params;

// Laws of the device-resident MTP drafts (device SoA), indexed by (slot, j), j < max_drafts: the law q_{j+1} of the
// draft d_{j+1} the slot's next verify checks with row j. n = 0: one-hot at the draft (greedy drafts); 0 < n <=
// Q36K_SAMPLE_DRAFT_TOP_K: q(id[i]) = exp(logq[i]), i < n, q = 0 elsewhere. Written only by the draft sampling pass, in
// the same step as the drafts themselves (a zeroed buffer: all one-hot). A struct with n == NULL means "every draft
// one-hot".
typedef struct {
  int32_t* n;   // [num_slots][max_drafts]
  int32_t* id;  // [num_slots][max_drafts][Q36K_SAMPLE_DRAFT_TOP_K]
  float* logq;  // [num_slots][max_drafts][Q36K_SAMPLE_DRAFT_TOP_K]
  int64_t max_drafts;
  int64_t num_slots;
} q36k_sample_draft_q;
