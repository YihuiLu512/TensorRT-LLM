# q36k host-code style

Rules for the host side of the kernels: the Rust code in `crates/q36k/src` that checks arguments, selects kernels and
launches them, and its mirror in the Python extension `crates/q36k-py`. The goal is that every operation reads the same
way: after reviewing one, the others hold no surprises. Where these rules leave a choice open, copy what the other
areas already do; where two areas differ, that is a bug in one of them.

The vendored ports (`trtllm/`, `attn/fmha.rs`, `moe/runner.rs`, `moe/fimoe/`) keep the shape of their upstream so they
can be diffed against it; only their boundary follows these rules ([Vendored ports](#vendored-ports)). Kernel Factory
code (`attn/kf.rs`, `attn/kf/planner.rs`, `cute/kf.rs`, the `attn_dl` decode) is ours and follows every rule.

## Layers

| layer | where | returns | pointers | stream |
|---|---|---|---|---|
| area API | `pub` items of `attn`, `gdn`, `gemm`, `moe`, `misc`, `sample`, `die`, `engine` | `crate::Result<T>` | `DevPtr`, `Option<DevPtr>` | `Stream`, last |
| internal launchers | `pub(crate)` / private fns of the area modules and `cute` | `crate::Result<T>` | `DevPtr` | `Stream`, last |
| launch infrastructure | `launch`, `cubins`, `blobs`, `common`, `tune` | `CUresult` / `Result<_, CUresult>` allowed | raw allowed | `CUstream` allowed |
| driver API | `ffi` | `CUresult` | raw | `CUstream` |
| vendored ports | see above | as upstream | as upstream | as upstream |

Above the launch infrastructure no function returns a bare `CUresult`, takes `*mut c_void` / `CUstream`, or is a safe
`fn` that launches.

## Files

- `src/lib.rs`: the crate doc and the model-wide fixed dimensions (`HIDDEN`, ...), which several areas use.
- `src/<area>.rs`: the area's module doc, its `Fixed dimensions and bounds`, shared public types, `func_attrs`, `init`,
  re-exports of the families' public items, and operations small enough not to need a file of their own.
- `src/<area>/<family>.rs`: one kernel family (one cubin or one closely related group of kernels) and its operations.
  A file past ~800 lines is split by family. A family large enough to split by concern keeps `src/<area>/<family>.rs`
  and adds files under `src/<area>/<family>/` named for the concern: `shipped.rs` (shipped tactic table),
  `autotune.rs`, `workspace.rs`.
- Every area and family file uses these sections, in this order, each opened by a rule of exactly 120 columns
  `// ---- <Name> -----...` (omit empty ones):
  1. `Fixed dimensions and bounds` (area file: every `pub const` of the area, including bounds the families check)
  2. `Public types`
  3. `Kernel parameters` (the `#[repr(C)]` parameter structs and the launch constants of the file's kernels)
  4. `Tactics` (tables, `select_*`, shipped tables; `func_attrs` is the last item)
  5. `Operations` (`init` is the first item)
  6. `Launchers`
  7. `Tests` (`#[cfg(test)] mod tests`)
- Module doc (`//!`) of an area file: a first line saying what the area computes, then these labelled paragraphs, in
  this order, with these exact labels (omit one that does not apply):
  - `Kernels:` one bullet per family, exactly
    ``- family `<file>`: cubin `<name>` (`csrc/<path>`): [`op`], [`op`], ...``; third-party provenance is one sentence
    after the bullets: ``Derived from <project> <version> (<license>): <families>.``
  - `Numerics:` what a caller must know about rounding, accumulation and determinism.
  - `Layouts:` the layouts several operations share.
  - `Signatures:` the area's dimension order (see [Signatures](#signatures)).
  - `Graph capture:` which operations are capturable and which allocate, synchronize or load modules.
  A family file's doc is its first line plus a `Kernels:` line for its cubin. No benchmark history, run names or
  percentages: those go in `docs/performance.md` or the commit message. A short "why" for a non-obvious choice (one or
  two sentences, with the measured reason) stays next to the code it explains.

## Naming

One name per concept across the whole crate, Python surface included.

| concept | name | not |
|---|---|---|
| operation | verb or noun without area prefix: `attn::decode`, `misc::rmsnorm`; a variant of an operation adds a suffix: `decode_dl`, `prep_kv4`, `commit_rk` | `attn_decode`, `gemm_mxfp8`, `gdn_fi_launch` |
| count of things (variable, field) | `num_<things>`: `num_tokens`, `num_seqs`, `num_rows`, `num_pages`, `num_experts` | `n`, `nseq`, `nd`, `t`, `E` |
| GEMM problem dims | `m`, `n`, `k` (the only single-letter dims) | |
| sizing argument of a size function | `max_<things>` (`max_seqs`, `max_tokens`), `max_m` for GEMMs | `max_t` |
| area-wide bound constant | `MAX_<THINGS>` / `MAX_<DIM>` (`MAX_SEQS`, `MAX_TOKENS`, `MAX_HIDDEN`) | `MAX_NUM_TOKENS`, `<X>_MAX` |
| operation-specific bound | `<OP>_MAX_<DIM>` (`DECODE_MAX_Q_LEN`, `HIST_MAX_TOKENS`, `BF16_SKINNY_MAX_M`) | `MAX_DECODE_Q_LEN` |
| required multiple | `<X>_ALIGN` | `_MULTIPLE` |
| row stride of a 2-D array `x`, in elements | `ld_x` (`ld_out`, `ld_qkvz`) | `ldx`, `x_stride`, bare `ld` |
| stride between slots / pages of a pool, in elements | `<pool>_stride` (`page_table_stride`, `ssm_stride`) | |
| any size or offset in bytes | `<thing>_bytes`, `<THING>_BYTES` | `<thing>_size`, `SM_BYTES_X` |
| a count of tokens in a constant | `<THING>_TOKENS` (`PAGE_TOKENS`) | `PAGE_SIZE` |
| size function | `<thing>_bytes(...)`: `workspace_bytes`, `decode_kv4_workspace_bytes`, `state_bytes` | `*_workspace_size`, `layer_params_size` |
| workspace argument pair | `workspace: DevPtr, workspace_bytes: usize`, right before `stream` | |
| launch constants | `<KERNEL>_THREADS`, `<KERNEL>_CLUSTER`, `<KERNEL>_SMEM_BYTES`, `<KERNEL>` = the csrc kernel function name without `_kernel`, upper-cased (`mid3_decode_kernel` → `MID3_DECODE_THREADS`) | `THREADS_X`, `SM_BYTES` |
| kernel handle variable | `kernel` | `k`, `kern` (`k` is the `cubins::k` module) |
| kernel id module | `use crate::cubins::k::<cubin>;` then `<cubin>::<KEY>` | `k::<cubin>::<KEY>` inline, `kd`, `kp` |
| constants | `UPPER_SNAKE` | `K_` prefix, `kFoo` |
| error op string | the public item's path below the crate root: `"attn::decode"`, `"attn::commit_rk"`, `"sample::State::view"` | anything else |
| operation argument struct | `<Op>Args` (`gdn::DecodeArgs`) | |
| kernel parameter struct (`#[repr(C)]`, passed to a kernel) | `<Kernel>Params`, or `Params` when the file has one kernel | `*Args` |
| selectable kernel / backend / algorithm | tactic: `<Op>Tactic`, `<OP>_TACTICS`, `select_<op>` | variant, path, form, pick, kernel (for the choice) |
| autotune shape | `<Op>TuneShape` (`Mxfp8TuneShape`, `ForwardTuneShape`) | `TuneShape` |
| state / checkpoint / draft-queue views | `state`, `ckpt`, `batch`, `draft_q` | `st`, `ck`, `dq` |

Device-struct field names (the `#[repr(C)]` mirrors checked by the `csrc/cubins/abi_*.cu` probes) keep the device names;
they change only together with the kernel sources.

The Python extension (`crates/q36k-py`) exports every binding and constant under the Rust name of the item it wraps
(`attn.workspace_bytes`, `gdn.NUM_K_HEADS`), with the Rust parameter names and order, and its error op strings are the
Rust op strings. A Rust struct passed to an operation (an `<Op>Args` sub-struct such as `gdn::State` or
`attn::PagedSeqs`) is a Python class of the same name; an associated function (`State::view`) is a `#[staticmethod]`
of that class; a Rust enum is a `#[pyclass(eq, eq_int, frozen, hash)]` (data-carrying: without `eq_int`) with the Rust
variant names, usable as a dict key; tests compare and key by those values, never by integers. `csrc/tests` uses
those names.

## Signatures

- Order: outputs; inputs; weights / parameters; per-batch metadata arrays (`positions`, `cu_seqlens_q`, `slots`, ...);
  dimension scalars (in the area's order, documented under `Signatures:` in the area doc); option scalars (`eps`,
  `softmax_scale`); `workspace, workspace_bytes`; `stream`. An in-place array counts as an output. `ld_x` follows `x`
  immediately.
- Types: device arrays `DevPtr`; optional device arrays `Option<DevPtr>` (never a null sentinel in a signature or an
  `<Op>Args`; a `#[repr(C)]` mirror of a device struct may carry a documented null); host arrays slices; dimensions,
  counts and leading dimensions `i64`; byte sizes and offsets `usize`; flags `bool` (not `i32`).
- More than 12 parameters: the operation takes `args: &<Op>Args` plus `stream`. Argument structs have `pub` fields in
  the order of the parameter list they replace, are `Clone + Copy`, and have no lifetime: sub-structs (`State`,
  `PagedSeqs`, ...) are embedded by value. A sub-struct groups device arrays, their strides and the extents that size
  its pool or view (`State.num_slots`, `RkKv.num_pages`); the launch's dimension scalars stay flat in the `<Op>Args`,
  in the area's order. Variants of one operation that share an `<Op>Args` take their extra
  arguments between `args` and `stream` (`prep_kv4(&args, page_bytes, stream)`).
- Every `unsafe fn` (public or not) has a `# Safety` section with exactly one of these texts, plus one line per extra
  requirement:

  ```text
  /// # Safety
  /// Every device array is valid for the shapes in `# Shapes` (or null where an argument is optional) in the current
  /// context, and `stream` is a valid stream of that context.
  ```

  ```text
  /// # Safety
  /// As [`<op>`]: every device array is valid for its shapes in the current context, and `stream` is a valid stream
  /// of that context.
  ```

  (the second for launchers and helpers below a public operation `<op>`).

## Shapes

Most dimensions are properties of the model and fixed in the kernels; only a few vary per call. The code says which is
which in three places:

1. **Fixed dimensions are constants, not parameters.** Each is defined once: model-wide ones in `lib.rs`, area ones in
   the area file's `Fixed dimensions and bounds`, as `pub const NAME: i64` (bytes: `usize`) with a one-line doc ending in
   ``(device: `kName`)`` when the kernel source names it. Other areas use that constant; they never redefine it. A
   fixed dimension never appears as a function parameter.
2. **Bounded dimensions** (a parameter the kernels accept within a range: `hidden <= MAX_HIDDEN`, `max_q_len` in
   `1..=DECODE_MAX_Q_LEN`) are parameters whose bounds are named constants, checked with `ensure!`, and whose error
   messages are built from those constants (`format!`), not from literals.
3. **Every public operation documents its shapes** in a `# Shapes` section, right after the summary and before
   `# Safety`: UPPER names are fixed dimensions or bounds (link the constant), lowercase names are parameters. Element
   types are written `bf16`, `f32`, `i32`, `u8`, `e4m3`, `e2m1` (FP4), `ue8m0` (MX scale), `e4m3 scale` (NVFP4
   scale); an opaque byte layout is `[.., X_BYTES] u8` with the layout described once in the area doc. Every
   constraint the operation checks appears here, inline on the array it constrains:
   ``- `x`: `[num_tokens, hidden]` bf16, row stride `ld_x` (a multiple of 8, `>= hidden`), 16-byte aligned``. Every
   checked bound is a `pub const` of the area's `Fixed dimensions and bounds` (host-only bounds too, marked
   "(host only)") and is linked here. Size functions and hooks carry no `# Shapes`; their doc says "for the shapes of
   [`<op>`]" (`_with_tactic` hooks: "Shapes as [`<op>`]", and the second `# Safety` text).

   ```text
   /// # Shapes
   /// - `out`: `[num_tokens, NUM_Q_HEADS * HEAD_DIM]` bf16, row stride `ld_out`
   /// - `q_fp8`: `[num_tokens, NUM_Q_HEADS, HEAD_DIM]` e4m3
   /// - `kv_cache`: `[num_pages, PAGE_BYTES]` u8 (layout: area doc)
   /// - `cu_seqlens_q`: `[num_seqs + 1]` i32
   /// - `num_seqs` in `0..=MAX_SEQS`; `max_q_len` in `1..=DECODE_MAX_Q_LEN`
   ```

**Checked against the device.** A constant whose value the kernel source names (`constexpr`, template argument,
`#define`) is asserted equal to it at build time: the area's probe `csrc/cubins/abi_<area>*.cu` prints it with
`C(NAME, kName)` and build.rs turns that row into `const _: () = assert!(crate::<path>::NAME as i128 == <value>)`.
The Rust side is a plain `const`; nothing else. A constant used by several kernels is checked against each of them.
Every probe file uses the same three macros, defined at its top:

```c
#define S(T, R) Q36K_ABI_STRUCT("crate::<area>::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::<area>::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::<area>::" #R, N)
```

An `R` that starts with `crate::` is taken as an absolute path (build.rs drops the area prefix), for constants of
another area or the crate root (`C(crate::HIDDEN, kBaK)`). A field whose Rust name differs from the device name uses a
fourth macro, defined only in the probes that need it: `#define FA(T, R, f, rf)` (`Q36K_ABI_FIELD_AS`). A constant
with no device name says so in its doc: "(host only)".

**Types of constants**: dimensions, counts and bounds `i64`; bytes and offsets `usize`; threads, cluster sizes and
dynamic shared memory `u32`; a constant used as a Rust array length or index (an array field of a `#[repr(C)]`
mirror, a host array) `usize`. Casts at use sites then disappear.

## Operation skeleton

```rust
/// <What it computes, one or two lines; formula in backticks.>
///
/// # Shapes
/// ...
///
/// # Safety
/// ...
pub unsafe fn rmsnorm(out: DevPtr, ld_out: i64, x: DevPtr, ld_x: i64, w: DevPtr, num_tokens: i64, hidden: i64,
                      eps: f32, stream: Stream) -> Result<()> {
    const OP: &str = "misc::rmsnorm";
    ensure!(num_tokens >= 0 && hidden_ok(hidden), Error::invalid_arg(OP, ...));
    if num_tokens == 0 {
        return Ok(());
    }
    ensure!(ld_ok(ld_out, hidden, 8) && out.is_aligned(16) && ..., Error::invalid_arg(OP, ...));
    let tactic = select_rmsnorm(num_tokens, hidden);
    launch_rows(OP, tactic, ..., stream)
}
```

In this order, without numbered comments:
1. every dimension scalar and bound;
2. a count of 0 returns `Ok(())` (every operation; no operation rejects an empty call);
3. pointers, leading dimensions (`common::ld_ok(ld, width, multiple)`), alignment, workspace;
4. the plan: tactic, grid, parameter struct;
5. the launch.

- Validation happens once, in the public operation (or the one shared `<op>_impl` / `<Type>::check(op)` it calls),
  never again in a launcher below it.
- Shared checks are functions next to the type they check (`State::check(op)`), with their message in one place.
- Several launches report through `Launches` (`l.add(launch!(..)); ...; l.result(OP)`); a launcher returning
  `Result` is chained with `?`. No hand-written `if r != CUDA_SUCCESS`.

## Errors

| class | when |
|---|---|
| `Error::invalid_arg` | an argument breaks the documented contract: a shape outside its bound, alignment, a missing pointer |
| `Error::unsupported` | the arguments are valid and within bounds, but no loaded kernel serves them (no tactic, no CuTe DSL set for this GPU, a GPU with more SMs than a table holds) |
| `Error::workspace` | the workspace is missing or too small |
| `Error::cuda` | a driver call or launch failed; carries the driver's `CUresult`, never a substitute code |

No `eprintln!` before returning an error: the message goes in the error, and it names the argument. Driver codes are
named constants from `ffi`.

## Tactics

An operation with more than one kernel for its arguments (instantiations, backends, algorithms) selects a tactic.
Expect most operations to become this as kernels are specialized per batch size: the pattern keeps one more
specialization to one more table row.

- **`<Op>Tactic` is one choice.** For a static table it is the row struct; for a set loaded at runtime (CuTe DSL,
  trtllm-gen) it is the id the set uses (`i32`, or a `Copy` struct when one tactic names several kernels, like
  `moe::ForwardTactic { tile, cfg }`); for a dispatcher over several backends it is an `enum` with one variant per
  backend. A variant carries only the backend parameters a caller may force through `<op>_force_tactic`
  (`gdn::PrefillTactic::ContextParallel { num_segments }`); everything else selection computes goes in the
  `<Op>Plan` returned with the tactic (`attn::PrefillPlan`, `gdn::PrefillPlan`).
- **One table per operation**, `const <OP>_TACTICS: &[<Op>Tactic]`; a single-kernel step is `const <STEP>_TACTIC`.
  Row fields, in this order: `name: &'static str` (stable, unique within the table, used in logs, tune caches and
  tests), `kernel: Kernel` or `kernels: [Kernel; N]` (one per variant the row covers, e.g. per output format),
  `threads: u32`, then `cluster: u32` and `smem_bytes: u32` when some row of the table needs them, then the keys and
  bounds it is selected by, typed `i64`. Values computed per call (a split count, a CTA count, shared memory that
  depends on the shape) go in the `<Op>Plan`, not the row. A row type shared by several tables is named after its
  kernel template (`RowTactic`, `RingTactic`). Nothing about a kernel is written in a second place. A tactic is
  identified by its `name`, never by address (a `const` table has no stable address).
- **Selection of a static table is a pure function** `fn select_<op>(shape..., sms: i32) -> &'static <Op>Tactic` (or
  `(&'static <Op>Tactic, <Op>Plan)` when selection also computes launch parameters; `Option<..>` when a valid shape can
  have no tactic, which the operation reports as `Error::unsupported`): no driver calls (device properties come in as
  arguments, `sms` last), no allocation, no state.
- **Tests**, per table `<table>` (the constant's name, lower-cased): `<table>_names_unique`, `<table>_covers_domain`,
  `<table>_boundaries`, `<table>_reachable`; per shipped table `<op>_shipped_keys_unique`, `<op>_shipped_covers_domain`,
  `<op>_shipped_boundaries`. One set may cover several tables generated by one macro (`norm_tactics_*`).
- **Function attributes derive from the tables**: each family file has `pub(super) fn func_attrs(out)` that iterates
  its tables (max dynamic shared memory, carveout, cluster flags); the area's `func_attrs` calls its families'.
- **Runtime-loaded sets** (CuTe DSL, trtllm-gen) pick through tuned cache → shipped table → heuristic, with the same
  functions in every such operation: `const <OP>_SHIPPED: &[<Op>Shipped]` (flat rows: keys, bound, tactic name);
  pure `fn shipped_<op>_row(shape...) -> Option<&'static <Op>Shipped>`; `fn tuned_<op>(&State, shape...)`,
  `fn shipped_<op>(&State, shape...)` and `fn heuristic_<op>(&State, shape...)`; `fn select_<op>(&State, shape...)`
  (the three stages in order, no caching); and `fn chosen_<op>(&mut State, shape...)` (`select_<op>` behind the
  per-shape cache). Each returns `Result<Option<<Op>Tactic>, trtllm::Error>` (the vendored validity check can fail;
  `None`: no tactic for the shape).
- **Hooks** for tests and tuning, when an operation exposes them, use these names and return types:
  `<op>_tactics(shape...) -> Result<Vec<<Op>Tactic>>`, `<op>_default_tactic(shape...) -> Result<Option<<Op>Tactic>>`
  (`None`: no tactic serves this valid shape; `Err`: bad arguments or nothing loaded),
  `<op>_tactic_name(tactic) -> Option<&'static CStr>`, `<op>_with_tactic(tactic, args..., stream)`,
  `<op>_force_tactic(Option<<Op>Tactic>) -> Option<<Op>Tactic>` (process-wide override, returns the previous one),
  `<op>_autotune(...)`, `<op>_autotune_reset()`.

## Launches

- Own kernels: `launch!(kernel, &cfg; args...)`; a single by-value struct parameter: `launch_struct(kernel, &cfg, &p)`.
  Foreign kernels: `launch_raw` / `launch_packed`. Nothing calls `cuLaunchKernelEx` directly.
- `LaunchConfig::pdl` by default; `LaunchConfig::pdl_if(enabled, ...)` when the caller decides (the attribute is
  present either way, with value `enabled && pdl_enabled()`). A `LaunchConfig::plain` launch carries the comment
  `// No PDL: <kernel> does not wait on griddepcontrol.` or `// No PDL: <reason>.`
- Grids and blocks are built with `dim1(x)` or `[x, y, z]` when 2-D/3-D; the config variable is `cfg`.
- Function attributes are set once at load (`func_attrs`, cute loader), never per launch.

## State

- Process-wide lazily computed values: `LazyLock`. Fallible one-time loads: `OnceLock<Result<..>>`.
- Per-device values: `common::PerDevice<T>`; device queries: `common::current_device()`, `common::sm_count()`.
- Mutexes: `common::lock(&m)` (recovers from poisoning).
- An area that loads modules outside graph capture has `pub fn init() -> Result<()>` in its area file; its operations
  work without it only where their docs say so. Startup-only operations (`die::probe`) are exempt.
- A failed `common::sm_count()` in an operation is `Error::cuda(OP, r)` (`.map_err(|r| Error::cuda(OP, r))?`); size
  functions and hooks may fall back with `unwrap_or`.

## Shared helpers

Use these; do not re-implement them: `crate::div_up`, `crate::round_up`, `DevPtr::is_aligned` / `non_null`,
`common::{cuda, context, current_device, sm_count, PerDevice, lock, ld_ok, ld_ok_msg}` (every leading-dimension check
is `ld_ok(ld_x, width, 8)` with the message `ld_ok_msg("ld_x", "<width>", 8)`),
`launch::{LaunchConfig, Launches, launch_struct}`, `ffi::CUDA_ERROR_*` constants, `tune::*` (including `TuneReport`,
`TUNE_REFRESH`) for autotuning.

## Vendored ports

Ports of upstream code keep upstream names, error types and control flow. At the boundary:
- their errors convert with `trtllm::Error::into_error(op)` (an `Error::unsupported` or `Error::cuda` carrying the
  message or code);
- they launch through `launch_raw` / `launch_packed`;
- the area operation that calls them follows every rule above.

## Small conventions

- "16-byte", never "16-B".
- Device names in docs: ``(device: `kName`)``.
- A tactic's `name` field, read only by tests and logs: `#[cfg_attr(not(test), allow(dead_code))]`.
- Tactic rows, `<Op>Args` and kernel parameter structs are `pub(crate)` unless the public API needs them.
