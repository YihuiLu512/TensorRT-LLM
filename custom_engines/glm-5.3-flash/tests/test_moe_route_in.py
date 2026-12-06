"""moe_fp4_fused with the routing inside the kernel (MoeFp4Args::rt_*: every CTA routes the tokens from the
router logits and builds the dispatch tables itself; over 4 tokens the routing is spread over the CTAs) vs
moe_dispatch_small (routing from the same logits) + moe_fp4_fused on its tables: expert-parallel rank 0 and 2 of
4 (72 local experts), NVFP4 and BF16 routed experts, 1-64 tokens, the shared expert in the same launch.
Bitwise equal routing ids / weights, every (token, slot) pair's expert output row (via pair_pos) and the shared
expert's rows expected; after every launch the counter buffer of the next launch must be zero.
Usage: test_moe_route_in.py [--tp]   (--tp: MoE tensor parallelism, rank 0 of 1 with all 288 experts, Il 512)
Expert-parallel cases "t0loc" (1-8 tokens): token 0's experts all on the rank (its logits raised on the rank's
experts), the case where its gate / up units start before the items (GLM_MOE_RT_T0): at Il 2048 its 256 units reach
past the entry claims (the queue's S2 slots under GLM_MOE_S2_EARLY).
--tp cases "ks" (1-8 tokens where moe_fp4_route_ks_ok): the in-kernel routing from moe_router_mma_ks's {key, score}
words vs the dispatch kernel's routing of moe_router_mma's logits (the same sums): bitwise ids, weights and rows.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from test_ops import S  # noqa: E402

ops = _glm5.ops
dev = "cuda"


def P(t):
    return t.data_ptr() if t is not None else 0

E, EP, H, IL, TOPK, IS = 288, 4, 4096, 2048, 8, 512
if "--tp" in sys.argv:  # MoE tensor parallelism: every expert, the TP4 slice of its intermediate (down units of 2 x 128 rows)
    EP, IL = 1, 512
K1 = TOPK + 1
NLOC = E // EP
SCALE = 2.5
SMS = torch.cuda.get_device_properties(0).multi_processor_count
gen = torch.Generator(device=dev).manual_seed(0)


def experts(bf16):
    if bf16:
        w13 = (torch.randn(NLOC, 2 * IL, H, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
        w2 = (torch.randn(NLOC, H, IL, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
        return dict(w13=w13, w2=w2, sf13=None, sf2=None, a13=None, a2=None)
    w13 = torch.randint(0, 256, (NLOC, 2 * IL, H // 2), device=dev, dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (NLOC, H, IL // 2), device=dev, dtype=torch.uint8, generator=gen)
    sf13 = torch.randint(0x30, 0x40, (NLOC * ops.nvfp4_sf_bytes(2 * IL, H),), device=dev, dtype=torch.uint8,
                         generator=gen)
    sf2 = torch.randint(0x30, 0x40, (NLOC * ops.nvfp4_sf_bytes(H, IL),), device=dev, dtype=torch.uint8,
                        generator=gen)
    return dict(w13=w13, w2=w2, sf13=sf13, sf2=sf2, a13=torch.rand(NLOC, device=dev, generator=gen) * 1e-3 + 1e-4,
                a2=torch.rand(NLOC, device=dev, generator=gen) * 1e-3 + 1e-4)


SH = dict(sgu=(torch.randn(2 * IS, H, device=dev, generator=gen) * 0.02).to(torch.bfloat16),
          sdn=(torch.randn(H, IS, device=dev, generator=gen) * 0.02).to(torch.bfloat16))
WR = (torch.randn(E, H, device=dev, generator=gen) * 0.02).to(torch.bfloat16)
BIAS = torch.randn(E, device=dev, generator=gen) * 0.01
ctr = torch.zeros(ops.moe_fp4_ctr_size, device=dev, dtype=torch.int32)


def run(T, ep_rank, Wt, bf16, route_in, t0loc=False, ks=False):
    R = T * K1
    x = (torch.randn(T, H, device=dev, generator=torch.Generator(device=dev).manual_seed(T)) * 0.5).to(torch.bfloat16)
    logits = x.float() @ WR.float().t()  # (the same logits for both paths)
    if ks:  # (the tensor-core router's sums: its logits for the dispatch, its {key, score} words in the kernel)
        logits = torch.full((T, E), float("nan"), device=dev)
        assert ops.moe_router_mma(P(logits), P(x), P(WR), T, E, H, S())
        ksw = torch.zeros(T, E, device=dev, dtype=torch.int64)
        assert ops.moe_router_mma_ks(P(ksw), P(x), P(WR), P(BIAS), T, E, H, S())
    if t0loc:  # (token 0's top-k experts all on this rank)
        logits[0, ep_rank * NLOC:(ep_rank + 1) * NLOC] += 8.0
    ids = torch.full((R,), -7, device=dev, dtype=torch.int32)
    w = torch.zeros(R, device=dev)
    pos = torch.full((R,), -7, device=dev, dtype=torch.int32)
    rsrc = torch.empty(R, device=dev, dtype=torch.int32)
    off = torch.empty(NLOC + 2, device=dev, dtype=torch.int32)
    act = torch.full((NLOC + 1 + R,), -1, device=dev, dtype=torch.int32)
    na = torch.empty(1, device=dev, dtype=torch.int32)
    NX = max(T, 128)
    if bf16:
        xq = torch.zeros(NX, H, device=dev, dtype=torch.bfloat16)
        xq[:T] = x
        xs = torch.zeros(1, device=dev, dtype=torch.uint8)
        hq = torch.zeros(R + 128, IL, device=dev, dtype=torch.bfloat16)
    else:
        xq = torch.randint(0, 256, (NX, H // 2), device=dev, dtype=torch.uint8,
                           generator=torch.Generator(device=dev).manual_seed(1000 + T))
        xs = torch.randint(0x30, 0x40, (ops.nvfp4_sf_bytes(NX, H),), device=dev, dtype=torch.uint8,
                           generator=torch.Generator(device=dev).manual_seed(2000 + T))
        hq = torch.zeros(R + 128, IL // 2, device=dev, dtype=torch.uint8)
    hsa = torch.zeros((NLOC + 1) * ops.nvfp4_sf_bytes(128, IL), device=dev, dtype=torch.uint8)
    y = torch.zeros(R + T, H, device=dev, dtype=torch.bfloat16)
    sh_h = torch.zeros(T, IS, device=dev, dtype=torch.bfloat16)
    sh_part = torch.zeros(IS // 64 * 4 * 128 * ((T + 15) // 16 * 16), device=dev)
    kw = {}
    if route_in:
        kw = dict(rt_logits=P(ksw if ks else logits), rt_bias=P(BIAS), rt_E=E, rt_topk=TOPK, rt_lo=ep_rank * NLOC,
                  rt_scale=SCALE, rt_ids=P(ids), rt_w=P(w), rt_pos=P(pos), rt_ks=ks)
    elif T <= 32:  # (the dispatch kernel routes up to 32 tokens itself)
        ops.moe_dispatch_small(P(pos), P(rsrc), P(off), P(act), P(na), P(ids), T, K1, E + 1, S(), mt_rows=1 << 20,
                               ep=EP, ep_rank=ep_rank, shared_mode=1, shared_rows=T * TOPK, logits=P(logits),
                               bias=P(BIAS), scale=SCALE, ids_out=P(ids), w_out=P(w))
    else:
        ops.moe_route_warp(P(ids), P(w), P(logits), P(BIAS), T, E, TOPK, SCALE, S(), shared_id=E)
        ops.moe_dispatch_small(P(pos), P(rsrc), P(off), P(act), P(na), P(ids), T, K1, E + 1, S(), mt_rows=1 << 20,
                               ep=EP, ep_rank=ep_rank, shared_mode=1, shared_rows=T * TOPK)
    ops.moe_fp4_fused(P(act), P(na), P(off), P(rsrc), P(xq), P(xs), NX, P(Wt["w13"]), P(Wt["sf13"]),
                      P(Wt["a13"]), P(Wt["w2"]), P(Wt["sf2"]), P(Wt["a2"]), P(hq), P(hsa), R + 128, P(y), P(ctr),
                      H, IL, NLOC, 10.0, 0.05, T, SMS, S(), bf16=bf16, sh_inter=IS, sh_x=P(x), sh_x_rows=T,
                      sh_T=T, sh_gu=P(SH["sgu"]), sh_dn=P(SH["sdn"]), sh_h=P(sh_h), sh_h_rows=T,
                      sh_part=P(sh_part), sh_y=P(y[T * TOPK:]), sh_ldy=H, **kw)
    torch.cuda.synchronize()
    # (the counters: the header's other words and the buffer of the next launch are zero)
    par, hdr, sz = int(ctr[0]) & 1, ops.moe_fp4_ctr_hdr, ops.moe_fp4_ctr_buf
    assert bool((ctr[1:hdr] == 0).all()) and bool((ctr[hdr + par * sz:hdr + (par + 1) * sz] == 0).all()), \
        "counters of the next launch not zero"
    return ids, w, pos, y


def main():
    ok = bad = 0
    for bf16 in (False, True):
        Wt = experts(bf16)
        for ep_rank in ((0, 2) if EP > 1 else (0,)):
            cases = [(T, False) for T in (1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 33, 40, 48, 64)]
            if EP > 1:
                cases += [(T, True) for T in (1, 2, 3, 4, 5, 8)]  # (5-8: within each CTA, GLM_MOE_RT_LOCAL_T)
            cases = [(T, t0loc, False) for T, t0loc in cases]
            cases += [(T, False, True) for T in range(1, 9) if ops.moe_fp4_route_ks_ok(T, H, IL, IS, bf16)]
            for T, t0loc, ks in cases:
                a = run(T, ep_rank, Wt, bf16, False, t0loc, ks)
                b = run(T, ep_rank, Wt, bf16, True, t0loc, ks)
                same = torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
                pa, pb = a[2].long(), b[2].long()
                same = same and torch.equal(pa >= 0, pb >= 0) and torch.equal(pa[pa < 0], pb[pb < 0])
                m = pa >= 0
                same = same and torch.equal(a[3][pa[m]].view(torch.int16), b[3][pb[m]].view(torch.int16))
                rows = int(m.sum())
                print(f"{'bf16' if bf16 else 'nvfp4'} rank {ep_rank} T={T:2d}{' t0loc' if t0loc else ''}{' ks' if ks else ''}: "
                      f"{rows:3d} pair rows "
                      f"{'OK' if same else 'MISMATCH'}", flush=True)
                ok += same
                bad += not same
    print(f"{ok} ok, {bad} bad")
    print("ALL OK" if bad == 0 else "FAILED")


if __name__ == "__main__":
    main()
