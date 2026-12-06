"""The extension module `_q36k` (crates/q36k-py) exports exactly its init function `PyInit__q36k` and no
STB_GNU_UNIQUE symbol.

No q36k symbol may interpose on another library's in the process. (The former C++ library exported the trtllm-gen
FMHA kernel factory singleton `TllmFmhaKernelFactory::Get()::sFactory` as STB_GNU_UNIQUE, which bound a FlashInfer
>= 0.7.3 loaded into the same process to q36k's older factory: SIGFPE in trtllm_batch_decode_with_kv_cache.) The module
is located, not imported. No GPU needed.
"""
import importlib.util
import subprocess


def _path():
    spec = importlib.util.find_spec("_q36k")
    assert spec is not None and spec.origin, "_q36k not on PYTHONPATH (see csrc/tests/q36k.py)"
    return spec.origin


def test_exports_are_exactly_the_init_function():
    out = subprocess.run(["nm", "-D", "--defined-only", _path()], check=True, capture_output=True, text=True).stdout
    syms = {line.split()[-1]: line.split()[-2] for line in out.splitlines() if line.strip()}
    assert syms == {"PyInit__q36k": "T"}, sorted(syms.items())[:20]


def test_no_unique_symbols():
    out = subprocess.run(["readelf", "-W", "--dyn-syms", _path()], check=True, capture_output=True, text=True).stdout
    unique = [line for line in out.splitlines() if " UNIQUE " in line]
    assert not unique, unique[:20]
