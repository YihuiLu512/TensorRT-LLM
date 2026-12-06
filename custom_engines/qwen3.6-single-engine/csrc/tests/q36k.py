"""The q36k kernel API for the kernel tests and benchmarks: the Python extension `_q36k` (crates/q36k-py) + torch helpers.

Build and install the extension (repo root; the usual q36k build environment: Q36K_CUBIN_DIR; on ComputeLab under
the scratch build tree with its CARGO_TARGET_DIR), then put its directory on PYTHONPATH:
    cargo build --release --manifest-path crates/q36k-py/Cargo.toml --target-dir ${CARGO_TARGET_DIR:-target}
    mkdir -p ${CARGO_TARGET_DIR:-target}/py
    cp ${CARGO_TARGET_DIR:-target}/release/lib_q36k.so ${CARGO_TARGET_DIR:-target}/py/_q36k.abi3.so
    PYTHONPATH=${CARGO_TARGET_DIR:-target}/py python3 -m pytest -q csrc/tests/test_misc.py
(`_q36k.abi3.so`: a cp312-abi3 module, importable by every CPython >= 3.12. A Q36K_CHECK_ONLY=1 build has no kernels:
it imports, and every kernel launch raises CudaError.)

Usage in tests:
    from q36k import misc, ptr, stream
    misc.rmsnorm(ptr(out), ld_out, ptr(x), ld_x, ptr(w), num_tokens, hidden, eps, stream())

One submodule per q36k area (attn, gdn, gemm, moe, misc, sample, engine, die) and tune (q36k::tune), functions named
and parameterized as in q36k (`q36k::misc::rmsnorm` -> `misc.rmsnorm`); device pointers, streams and events are ints
(None = NULL); results are return values. A failure raises `Error` (a RuntimeError) as one of InvalidArgError,
UnsupportedError, CudaError, WorkspaceError (attributes `op`, `code`).
"""
import torch

from _q36k import (BUNDLE_SM, CudaError, Error, InvalidArgError, UnsupportedError, WorkspaceError,  # noqa: F401
                   attn, die, engine, gdn, gemm, misc, moe, pdl_enabled, preload_kernels, sample, set_pdl, tune)


def ptr(t):
    """Device pointer of a torch tensor (or None -> NULL)."""
    return 0 if t is None else t.data_ptr()


def stream():
    """The current torch stream's handle."""
    return torch.cuda.current_stream().cuda_stream
