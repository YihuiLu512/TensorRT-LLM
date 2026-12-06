"""RubiKV page packer for kernel tests (torch, on the GPU), written from the format spec (q36k/attn.h "RubiKV
compressed target KV"; experiment ref/rubikv-n4-spec.md sections 3.2 and 5.1) independently of the engine's
encoder: MX encode of 64-token units (rk_mx: E in {E0 - 1, E0, E0 + 1}, least tree-summed squared error, ties to
the smaller E; E2M3 / E2M1 RN-even), codes packed into the 43,008 B slab (canonical K-major planes, pack6 / pack4,
UE8M0 scale images), V scale bytes in c-units (127 + E + delta[ch]).

Values are in c-units (the FP8 window codes' units): K encodes zs = c, V zs = c / 2^delta[ch]; the decoded value of
a stored key / value is grid(code) * 2^(byte - 127).
"""
import torch

PAGE = 128
SLAB = 43008
OFF = dict(KF=0, KX=12288, KC=12800, KS=20992, VF=21504, VX=33792, VC=34304, VY=42496)
WINDOW_UNITS = 16
SINKS = 16
RING = 10  # window pages per sequence slot in the tests' window pool layout (window_page)
FP8 = torch.float8_e4m3fn


def ws_of(p0):
    """First key of the FP8 window for a step whose first row is p0 (rows of the step read [ws, L) from the window
    pages)."""
    return 64 * max(0, (p0 + 1) // 64 - WINDOW_UNITS)


def window_page(slot, k, num_slots):
    """Window page id the tests give block k of the sequence in sinks slot `slot`: a pool of RING * num_slots pages in
    two die halves (block parity = die), page (k % RING & 1) * num_slots * RING / 2 + slot * RING / 2 + k % RING / 2."""
    r = k % RING
    return (r & 1) * num_slots * (RING // 2) + slot * (RING // 2) + r // 2


def window_table(slots, kv_lens, q_lens, num_slots, stride):
    """i32 window page table [B][stride] (-1: none) of sequences with sinks slots[b] and rows [kv - q, kv): blocks
    [ws(p0) / 128, ceil(kv / 128)) get window_page ids (blocks below the window: none)."""
    t = torch.full((len(kv_lens), stride), -1, dtype=torch.int32)
    for b, (L, q) in enumerate(zip(kv_lens, q_lens)):
        nb = -(-L // PAGE)
        assert nb <= stride, f"window table stride {stride} < {nb} blocks"
        for k in range(ws_of(L - q) // PAGE, nb):
            t[b, k] = window_page(int(slots[b]), k, num_slots)
    return t

# ---- MX encode (spec 3.2) ----------------------------------------------------------------------------------------
def _floor_log2(a):
    return (torch.frexp(a)[1] - 1).to(a.dtype)


def grid(x, mbits, vmax):
    a = x.abs()
    e = _floor_log2(a.clamp(min=2.0 ** -100)).clamp(min=0.0)
    step = torch.exp2(e - float(mbits))
    return torch.sign(x) * (torch.round(a / step) * step).clamp(max=vmax) + 0.0


def tree_sum(x):
    while x.shape[-1] > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x[..., 0]


def rk_mx(x, mbits):
    """x [..., 32] fp32 -> (dequantized values, E [...]) for E2M3 (mbits 3) / E2M1 (mbits 1)."""
    vmax = 7.5 if mbits == 3 else 6.0
    amax = x.abs().amax(-1).clamp(min=2.0 ** -100)
    e0 = _floor_log2(amax) - 2.0
    best = berr = bex = None
    for de in (-1.0, 0.0, 1.0):
        s = torch.exp2(e0 + de)[..., None]
        q = grid(x / s, mbits, vmax) * s
        err = tree_sum((q - x).square())
        if best is None:
            best, berr, bex = q, err, e0 + de
        else:
            m = err < berr
            best = torch.where(m[..., None], q, best)
            berr = torch.where(m, err, berr)
            bex = torch.where(m, e0 + de, bex)
    return best, bex


def _codes(a, mbits):
    """grid values a (|a| <= 7.5 / 6) -> E2M3 / E2M1 codes (sign << (mbits + 2) | expfield << mbits | mant)."""
    mag = a.abs()
    e = _floor_log2(mag.clamp(min=2.0 ** -100))
    sub = mag < 1
    expf = torch.where(sub, torch.zeros_like(e), e + 1)
    mant = torch.where(sub, mag * (1 << mbits), (mag / torch.exp2(e) - 1) * (1 << mbits))
    sign = (a < 0).to(torch.int32)
    return (sign << (mbits + 2)) | (expf.to(torch.int32) << mbits) | mant.round().to(torch.int32)


# ---- byte layout (spec 5.1) --------------------------------------------------------------------------------------
def pack6(c):
    """[N, 128] 6-bit codes -> [N, 96] bytes, value i at bits [6 i, 6 i + 6) LSB-first."""
    c = c.to(torch.int64).view(c.shape[0], 32, 4)
    w = c[..., 0] | (c[..., 1] << 6) | (c[..., 2] << 12) | (c[..., 3] << 18)
    return torch.stack([w & 255, (w >> 8) & 255, (w >> 16) & 255], -1).view(c.shape[0], 96).to(torch.uint8)


def pack4(c):
    c = c.to(torch.int64).view(c.shape[0], 64, 2)
    return (c[..., 0] | (c[..., 1] << 4)).to(torch.uint8)


def canon(rows):
    """[R, Kb] bytes -> canonical no-swizzle K-major image: byte (r, k) at (r/8)(Kb/16)128 + (k/16)128 + (r%8)16 + k%16."""
    R, Kb = rows.shape
    return rows.view(R // 8, 8, Kb // 16, 16).permute(0, 2, 1, 3).reshape(-1)


def scale_image(s):
    """[128 n][4 b] bytes -> 512 B: byte (n, b) at (n % 32) 16 + (n / 32) 4 + b."""
    return s.view(4, 32, 4).permute(1, 0, 2).reshape(-1)


def encode_block(ck, cv, delta, with_delta=True):
    """One head's 128 tokens (both units) -> (slab uint8 [43008], decoded K [128, 256], decoded V [128, 256]).
    ck, cv: [128, 256] fp32 c-unit values (e4m3 window codes); delta: [256] V scale offsets (0 / 1)."""
    slab = torch.empty(SLAB, dtype=torch.uint8, device=ck.device)
    qk3, ek3 = rk_mx(ck[:, :128].reshape(128, 4, 32), 3)
    qk1, ek1 = rk_mx(ck[:, 128:].reshape(128, 4, 32), 1)
    dk = torch.cat([qk3.reshape(128, 128), qk1.reshape(128, 128)], 1)
    slab[OFF["KF"]:OFF["KX"]] = canon(pack6(_codes(qk3.reshape(128, 128) / torch.exp2(ek3).repeat_interleave(32, 1), 3)))
    slab[OFF["KX"]:OFF["KC"]] = scale_image((127 + ek3).to(torch.uint8))
    slab[OFF["KC"]:OFF["KS"]] = canon(pack4(_codes(qk1.reshape(128, 128) / torch.exp2(ek1).repeat_interleave(32, 1), 1)))
    slab[OFF["KS"]:OFF["VF"]] = scale_image((127 + ek1).to(torch.uint8))
    scale = torch.exp2(delta)[:, None]                   # [256, 1]
    zt = cv.t() / scale                                  # [256 ch, 128 tok]
    qv3, ev3 = rk_mx(zt[:128].reshape(128, 4, 32), 3)
    qv1, ev1 = rk_mx(zt[128:].reshape(128, 4, 32), 1)
    dv = torch.cat([qv3.reshape(128, 128), qv1.reshape(128, 128)], 0) * scale  # [256, 128], c-units
    dl = delta.to(torch.int32) if with_delta else torch.zeros_like(delta, dtype=torch.int32)
    slab[OFF["VF"]:OFF["VX"]] = canon(pack6(_codes(qv3.reshape(128, 128) / torch.exp2(ev3).repeat_interleave(32, 1), 3)))
    slab[OFF["VX"]:OFF["VC"]] = scale_image((127 + ev3.to(torch.int32) + dl[:128, None]).to(torch.uint8))
    slab[OFF["VC"]:OFF["VY"]] = canon(pack4(_codes(qv1.reshape(128, 128) / torch.exp2(ev1).repeat_interleave(32, 1), 1)))
    slab[OFF["VY"]:SLAB] = scale_image((127 + ev1.to(torch.int32) + dl[128:, None]).to(torch.uint8))
    return slab, dk, dv.t().contiguous()


def stale_unit1(slab, g):
    """Overwrite the bytes of unit 1 (tokens 64-127) of a slab with garbage (a C-half page's never-written unit), scale
    bytes including 0xFF (UE8M0 NaN)."""
    def rnd(n):
        return torch.randint(0, 256, (n,), dtype=torch.uint8, device=slab.device, generator=g)

    def idx_rows(off, kb, r0, r1):  # canonical image bytes of rows [r0, r1)
        r = torch.arange(r0, r1, device=slab.device)[:, None]
        k = torch.arange(kb, device=slab.device)[None, :]
        return (off + (r // 8) * (kb // 16) * 128 + (k // 16) * 128 + (r % 8) * 16 + k % 16).reshape(-1)

    def idx_cols(off, kb, c0, c1):  # canonical image bytes of columns [c0, c1) of all 128 rows
        r = torch.arange(128, device=slab.device)[:, None]
        k = torch.arange(c0, c1, device=slab.device)[None, :]
        return (off + (r // 8) * (kb // 16) * 128 + (k // 16) * 128 + (r % 8) * 16 + k % 16).reshape(-1)

    def img(off, ns, bs):  # scale image bytes (n, b)
        n = torch.tensor(ns, device=slab.device)[:, None]
        b = torch.tensor(bs, device=slab.device)[None, :]
        return (off + (n % 32) * 16 + (n // 32) * 4 + b).reshape(-1)

    for i in (idx_rows(OFF["KF"], 96, 64, 128), idx_rows(OFF["KC"], 64, 64, 128), idx_cols(OFF["VF"], 96, 48, 96),
              idx_cols(OFF["VC"], 64, 32, 64), img(OFF["KX"], range(64, 128), range(4)),
              img(OFF["KS"], range(64, 128), range(4)), img(OFF["VX"], range(128), (2, 3)),
              img(OFF["VY"], range(128), (2, 3))):
        slab[i] = rnd(i.numel())
    for off in (OFF["KX"], OFF["VY"]):  # some NaN scale bytes for sure
        slab[img(off, [64 + 5, 127] if off == OFF["KX"] else [3, 77], (3,))] = 0xFF


def fp8_page_rows(ck, cv):
    """[rows, 256] K, V c-unit values -> today's page rows [rows, 512] e4m3 (exact: values are e4m3 codes)."""
    return torch.cat([ck, cv], -1).to(FP8)
