# csrc

The q36k GPU kernels (CUDA C++) and the build of the kernel bundle that `crates/q36k` embeds (`DESIGN.md`, Layout).
Not part of the open-source release (`.release-exclude`); the release builds against the prebuilt bundle.

## Layout

```text
<area>/          kernel translation units (TUs) and the area's private device headers (<area>_*.cuh)
common/          cross-area kernels (engine, die) and cross-area device headers (pdl.cuh, ptx.cuh, die.cuh)
include/q36k/    one public header per area: fixed shapes, layout constants, the C structs Rust mirrors
cubins/          the bundle build: build.sh, package.sh, manifest.py, metainfo.py; units/<area>.txt (the TUs);
                 abi_*.cu (layout probes); collect/*.sh (foreign blobs); cute/ (CuTe DSL export of python/cutedsl)
third_party/     vendored FlashInfer code and cubin tables (third_party/README.md)
tests/           kernel tests test_<area>.py and benchmarks bench_*.py, through crates/q36k-py (tests/q36k.py)
```

The areas (`attn`, `gdn`, `gemm`, `moe`, `misc`, `sample`, `common`) are those of `crates/q36k/src/<area>`,
`crates/q36k/kernels/<area>.tsv`, `tests/test_<area>.py` and `python/cutedsl/<area>`. Exception:
`gemm/mxfp8.h` and `gemm/mxfp8_device.cuh` are included by the gdn and moe areas as well.

## Conventions

- **Units.** One TU is one cubin, listed in `cubins/units/<area>.txt` as `<area>_<op>` (`<area>` alone for an area of
  one TU; `common`'s predate the rule: `engine`, `die`). A unit line carries nvcc flags only when its TU needs them
  (the vendored code's include directories and defines). The cubin name is the kernel-id module
  `crate::cubins::k::<cubin>`, so renaming a unit or a kernel changes the bundle's manifest: a new bundle version.
- **File preamble.** (1) What the file holds, then `(launched by crates/q36k/src/<area>[/<file>].rs; see
  include/q36k/<area>.h)`. (2) Provenance, for adapted code only: `Adapted from <project> <version or commit>
  <path> (<licence>) for <what>`. (3) Design notes. Host entry points are named as the Rust functions,
  `q36k::<area>::<op>`.
- **Names.** Kernels `<op>_kernel` (snake_case, no area prefix: the cubin and namespace carry the area). Parameter
  records `Params`, or `<Role>Params` when a TU has several. Constants `kName`. Row strides `ld_<x>`.
- **Namespaces.** A new TU wraps its code in `namespace q36k::<area> { namespace { ... } }`. Existing TUs are mixed
  (`q36k::gdn`, `q36k::moe`, `q36k::mxfp8`, `q36k::mxskinny`, `q36k::mxfp4`, `q36k::tune` vs. anonymous only); the
  namespace is part of every kernel's manifest key, so unifying them waits for a bundle version bump.
- **Sections.** `// ---- <title> ` padded with `-` to column 120.
- **Public headers** (`include/q36k/<area>.h`): C (`<stdint.h>`), constants as `#define Q36K_<AREA>_<NAME>`, structs
  as `typedef struct { ... } q36k_<area>_<name>;`. No functions, no `extern "C"`. Device headers (`*.cuh`): C++
  (`<cstdint>`), `namespace q36k`.
- **ABI probes.** Every struct and constant Rust mirrors is checked by a probe `cubins/abi_<area>[_<part>].cu`, one per
  Rust module group (`abi_attn_dl.cu` checks `crate::attn::dl`), with the macros `S` / `F` / `C` of
  `crates/q36k/STYLE.md` over those of `cubins/abi_probe.h`.
- **PDL.** A kernel launched with PDL keeps the contract of `common/pdl.cuh` and documents what it reads before
  `pdl_wait()`.
- **Format.** The repository's `.clang-format` (Google, 120 columns, includes not sorted).
