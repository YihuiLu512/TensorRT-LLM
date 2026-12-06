"""Tests for the die helpers (q36k::die): SM -> die probe on die-localized memory.

Run on a GPU node:  PYTHONPATH=<dir of _q36k.abi3.so> python3 -m pytest -q csrc/tests/test_die.py (see q36k.py)

Also provides `localized(per_die_bytes)`: a uint8 torch tensor over one VA range whose first half is backed by die 0's
HBM and second half by die 1's (cuMemCreate with CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN), for the die-aware
kernel tests and benchmarks.
"""
import ctypes
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from q36k import die, ptr, stream  # noqa: E402

MAX_SMS = 256
PROBE_MIN = 64 << 20

_cu = ctypes.CDLL("libcuda.so.1")
_LOCALITY_DOMAIN_COUNT = 149
_PTR_ATTR_LOCALITY_DOMAIN_ORDINAL = 22


class _MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleTypes", ctypes.c_int), ("location", _MemLocation),
                ("win32HandleMetaData", ctypes.c_void_p), ("compressionType", ctypes.c_ubyte),
                ("gpuDirectRDMACapable", ctypes.c_ubyte), ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]


class _AccessDesc(ctypes.Structure):
    _fields_ = [("location", _MemLocation), ("flags", ctypes.c_int)]


def _cu_check(r, what):
    if r != 0:
        raise RuntimeError(f"{what}: CUDA driver error {r}")


def domain_count():
    torch.cuda.init()
    dev = ctypes.c_int()
    _cu_check(_cu.cuDeviceGet(ctypes.byref(dev), torch.cuda.current_device()), "cuDeviceGet")
    n = ctypes.c_int()
    if _cu.cuDeviceGetAttribute(ctypes.byref(n), _LOCALITY_DOMAIN_COUNT, dev) != 0:
        return 1
    return max(n.value, 1)


class _Localized:
    """Owner of a die-split VMM range; exposes __cuda_array_interface__ for torch.as_tensor."""

    def __init__(self, per_die):
        torch.cuda.init()
        ordinal = torch.cuda.current_device()
        prop = _AllocProp()
        prop.type = 1  # PINNED
        prop.location.type = 6  # DEVICE_LOCALITY_DOMAIN
        gran = ctypes.c_size_t()
        prop.location.id = ordinal
        _cu_check(_cu.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 1), "granularity")
        g = gran.value
        per_die = (per_die + g - 1) // g * g
        self.per_die, self.bytes = per_die, 2 * per_die
        va = ctypes.c_uint64()
        _cu_check(_cu.cuMemAddressReserve(ctypes.byref(va), ctypes.c_size_t(self.bytes), ctypes.c_size_t(g),
                                          ctypes.c_uint64(0), ctypes.c_uint64(0)), "cuMemAddressReserve")
        self.va = va.value
        self.mapped = []
        for dom in range(2):
            prop.location.id = ordinal | (dom << 8)
            h = ctypes.c_uint64()
            _cu_check(_cu.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(per_die), ctypes.byref(prop),
                                      ctypes.c_uint64(0)), "cuMemCreate")
            r = _cu.cuMemMap(ctypes.c_uint64(self.va + dom * per_die), ctypes.c_size_t(per_die), ctypes.c_size_t(0),
                             h, ctypes.c_uint64(0))
            _cu.cuMemRelease(h)
            _cu_check(r, "cuMemMap")
            self.mapped.append(dom * per_die)
        acc = _AccessDesc()
        acc.location.type = 1  # DEVICE
        acc.location.id = ordinal
        acc.flags = 3
        _cu_check(_cu.cuMemSetAccess(ctypes.c_uint64(self.va), ctypes.c_size_t(self.bytes), ctypes.byref(acc),
                                     ctypes.c_size_t(1)), "cuMemSetAccess")
        self.__cuda_array_interface__ = {"shape": (self.bytes,), "typestr": "|u1", "data": (self.va, False),
                                         "version": 3, "strides": None}

    def __del__(self):
        torch.cuda.synchronize()
        for off in self.mapped:
            _cu.cuMemUnmap(ctypes.c_uint64(self.va + off), ctypes.c_size_t(self.per_die))
        _cu.cuMemAddressFree(ctypes.c_uint64(self.va), ctypes.c_size_t(self.bytes))


def localized(per_die_bytes):
    """uint8 tensor [2 * per_die] (per_die rounded up to the VMM granularity): die 0 then die 1. The tensor keeps
    its owner alive through the `_owner` attribute."""
    owner = _Localized(per_die_bytes)
    t = torch.as_tensor(owner, device="cuda")
    t._owner = owner
    return t


def domain_of(addr):
    d = ctypes.c_int(-2)
    _cu_check(_cu.cuPointerGetAttribute(ctypes.byref(d), _PTR_ATTR_LOCALITY_DOMAIN_ORDINAL, ctypes.c_uint64(addr)),
              "cuPointerGetAttribute")
    return d.value


def probe():
    """(sm_die device tensor [MAX_SMS] uint8, host list, latencies [MAX_SMS, 2] float)."""
    pool = localized(PROBE_MIN)
    per_die = pool.numel() // 2
    sm_die = torch.empty(MAX_SMS, dtype=torch.uint8, device="cuda")
    lat = torch.empty(MAX_SMS, 2, dtype=torch.float32, device="cuda")
    die.probe(sm_die=ptr(sm_die), lat=ptr(lat), pool=ptr(pool), die_pool_bytes=per_die, stream=stream())
    torch.cuda.synchronize()
    return sm_die, sm_die.cpu().tolist(), lat.cpu()


needs_dies = pytest.mark.skipif(not torch.cuda.is_available() or domain_count() != 2, reason="needs a 2-die GPU")


@needs_dies
def test_localized_placement():
    buf = localized(4 << 20)
    half = buf.numel() // 2
    assert domain_of(buf.data_ptr()) == 0 and domain_of(buf.data_ptr() + half - 1) == 0
    assert domain_of(buf.data_ptr() + half) == 1 and domain_of(buf.data_ptr() + buf.numel() - 1) == 1
    buf.fill_(7)
    assert int(buf.sum()) == 7 * buf.numel()


@needs_dies
def test_probe():
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    _, host, lat = probe()
    dies = [d for d in host if d != 0xFF]
    assert len(dies) == sms, f"probed {len(dies)} of {sms} SMs"
    n1 = sum(dies)
    assert 0.4 * sms <= n1 <= 0.6 * sms, f"die 1 has {n1} of {sms} SMs"
    ratios, nears = [], []
    for s, d in enumerate(host):
        if d == 0xFF:
            continue
        near, far = float(lat[s, d]), float(lat[s, 1 - d])
        ratios.append(far / near)
        nears.append(near)
    print(f"\nSMs per die {sms - n1}/{n1}; far/near min {min(ratios):.3f} median {sorted(ratios)[len(ratios) // 2]:.3f}"
          f"; near median {sorted(nears)[len(nears) // 2]:.0f} cycles")
    assert min(ratios) > 1.05
    # Stable: a second probe gives the same table.
    _, host2, _ = probe()
    assert host2 == host
