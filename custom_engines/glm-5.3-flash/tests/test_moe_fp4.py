"""The NVFP4 tensor-core path: fp4_probe (one block-scaled MMA tile) and moe_fp4_fused (the fused
decode MoE kernel) against PyTorch references of the same arithmetic (dequantized NVFP4 operands,
bf16-rounded gate / up, SwiGLU, NVFP4 hidden rows), on moe_dispatch_small's work items with
expert parallelism and the shared-slot rows of a separate shared expert. The kernel's counters
must be zero again after every launch.
Usage: test_moe_fp4.py [--time]
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
from test_ops import P, S, report  # noqa: E402
from test_nvfp4 import dequant, gs_of, gu64_perm, quant, ref_quant  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(1)
SMS = torch.cuda.get_device_properties(0).multi_processor_count


def test_probe():
    ok = True
    for N in (8, 16):
        for K in (256, 4096):
            W = (torch.randn(128, K, device=dev) * 0.05).to(torch.bfloat16)
            X = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
            gw, gx = gs_of(W), gs_of(X)
            wq, wsf = quant(W, gw, True)
            xq, xsf = quant(X, gx, False)
            D = torch.empty(128, N, device=dev)
            ops.fp4_probe(P(wq), P(wsf), P(xq), P(xsf), P(D), N, K, S())
            ref = (dequant(wq, wsf, 128, K, gw, True) / gw) @ (dequant(xq, xsf, N, K, gx, False) / gx).T
            ok &= report(f"fp4_probe N={N} K={K}", D, ref, 1e-5)
    return ok


def swiglu_ref(h, Il, lim=10.0):
    gg, uu = h[..., :Il].clamp(max=lim), h[..., Il:].clamp(-lim, lim)
    return (gg * torch.sigmoid(gg) * uu).to(torch.bfloat16).float()


KINDS = {1: "S1", 2: "R1", 3: "S2", 4: "R2"}


def analyze_trace(tr, wide=False):
    """per-CTA unit timeline of one launch (globaltimer ns): unit time by kind, hidden-row waits,
    the launch's span and the CTAs' idle tails (the tall kernel records 28 units, then the
    producer's hidden-row and decode waits in slots 116 / 117, the MMA warp's first-stage waits in
    127)"""
    tr = tr.cpu().numpy().astype("int64")
    n_units = 30 if wide else 28
    t0 = tr[:, 0].min()
    span = (tr[:, 2].max() - t0) / 1e3
    ready = (tr[:, 1] - t0) / 1e3
    by = {}
    tails = []
    first = []
    for c in range(tr.shape[0]):
        last_done = tr[c, 1]
        for j in range(n_units):
            meta = tr[c, 4 + 4 * j]
            if meta == 0:
                break
            kind = KINDS.get(int(meta & 0xff), "?")
            deq, ld, done = tr[c, 5 + 4 * j], tr[c, 6 + 4 * j], tr[c, 7 + 4 * j]
            if j == 0:
                first.append((deq - t0) / 1e3)
            if done == 0:
                continue
            d = by.setdefault(kind, [[], []])
            d[0].append((done - deq) / 1e3)
            d[1].append((ld - deq) / 1e3)
            last_done = max(last_done, done)
        tails.append((tr[:, 2].max() - last_done) / 1e3)
    import statistics as st
    sp = (tr[:, 2] - tr[:, 1]) / 1e3
    print(f"   waits per CTA (us, p50): producer empty {st.median(tr[:, 124] / 1e3):.1f}, MMA full "
          f"{st.median(tr[:, 125] / 1e3):.1f}, MMA accumulator {st.median(tr[:, 126] / 1e3):.1f} of {st.median(sp):.1f}")
    if not wide:
        print(f"   producer: hidden-row waits {st.median(tr[:, 116] / 1e3):.1f}, unit decode "
              f"{st.median(tr[:, 117] / 1e3):.1f}; MMA waits for units' first stage {st.median(tr[:, 127] / 1e3):.1f} "
              f"(us per CTA, p50)")
    print(f"   trace: span {span:.1f} us, grid ready (after dependency wait) p50 {st.median(ready):.1f} us, "
          f"first dequeue p50 {st.median(first):.1f} us, idle tail p50 {st.median(tails):.1f} max {max(tails):.1f} us")
    for k in ("S1", "R1", "S2", "R2"):
        if k in by:
            u, w = by[k]
            print(f"   {k}: {len(u)} units, dequeue->epilogue done p50 {st.median(u):.2f} max {max(u):.2f} us, "
                  f"dequeue->first rows load p50 {st.median(w):.2f} max {max(w):.2f} us")


def run_fused(T, E, ep, ep_rank, H, Il, timing=False, bf16=False, Is=0, trace=False, wide=False, shT=None):
    """bf16: BF16 routed experts; Is > 0: a BF16 shared expert of intermediate size Is in the same
    launch (TP layout: its outputs in the shared-slot rows T * top_k + t of y)"""
    n, K1, topk = E // ep, 9, 8
    lo = ep_rank * n
    R = T * K1
    ids = torch.stack([torch.cat([torch.randperm(E, device=dev)[:topk], torch.tensor([E], device=dev)])
                       for _ in range(T)]).to(torch.int32)
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    gs1 = gs_of(x)
    if bf16:
        xq, xs, xrows = x, torch.zeros(1, device=dev, dtype=torch.uint8), x.float()
    else:
        xq, xs = quant(x, gs1, True)  # (token scales in the CUTLASS layout)
        xrows = dequant(xq, xs, T, H, gs1, True)
    pos = torch.empty(R, device=dev, dtype=torch.int32)
    rsrc = torch.empty(R, device=dev, dtype=torch.int32)
    off = torch.empty(n + 2, device=dev, dtype=torch.int32)
    act = torch.full((n + 1 + R,), -1, device=dev, dtype=torch.int32)
    na = torch.empty(1, device=dev, dtype=torch.int32)
    ops.moe_dispatch_small(P(pos), P(rsrc), P(off), P(act), P(na), P(ids), T, K1, E + 1, S(), mt_rows=1 << 20,
                           ep=ep, ep_rank=ep_rank, shared_mode=1, shared_rows=T * topk)
    # weights of the local experts
    w13 = (torch.randn(n, 2 * Il, H, device=dev) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(n, H, Il, device=dev) * 0.05).to(torch.bfloat16)
    gs2 = 100.0 / (6 * 448)
    perm = gu64_perm(Il)
    inv = torch.argsort(perm)
    q13, s13, q2, s2, a13, a2, d13, d2 = [], [], [], [], [], [], [], []
    if bf16:
        q13 = w13[:, perm].contiguous()
        q2 = w2
        d13 = [w13[g].float() for g in range(n)]
        d2 = [w2[g].float() for g in range(n)]
        s13 = s2 = a13 = a2 = torch.zeros(1, device=dev)
    else:
        for g in range(n):
            g13, g2 = gs_of(w13[g]), gs_of(w2[g])
            a, b = quant(w13[g][perm].contiguous(), g13, True)  # (gate / up rows interleaved by 64)
            q13.append(a)
            s13.append(b)
            d13.append(dequant(a, b, 2 * Il, H, g13, True)[inv])
            a, b = quant(w2[g], g2, True)
            q2.append(a)
            s2.append(b)
            d2.append(dequant(a, b, H, Il, g2, True))
            a13.append(gs1 * g13)
            a2.append(gs2 * g2)
        q13, s13, q2, s2 = [torch.stack(v) for v in (q13, s13, q2, s2)]
        a13 = torch.tensor(a13, device=dev)
        a2 = torch.tensor(a2, device=dev)
    hrows = R + 128
    hq = torch.zeros(hrows, Il if bf16 else Il // 2, device=dev, dtype=torch.bfloat16 if bf16 else torch.uint8)
    hsa = torch.zeros((n + 1) * ops.nvfp4_sf_bytes(128, Il), device=dev, dtype=torch.uint8)
    y = torch.zeros(R + T, H, device=dev, dtype=torch.bfloat16)
    ctr = torch.zeros(ops.moe_fp4_ctr_size, device=dev, dtype=torch.int32)
    sh = {}
    shT = T if shT is None else shT  # (attention DP: the shared expert of this rank's tokens only)
    if Is:
        wsg = (torch.randn(2 * Is, H, device=dev) * 0.05).to(torch.bfloat16)  # [gate; up]
        wsd = (torch.randn(H, Is, device=dev) * 0.05).to(torch.bfloat16)
        sgu = wsg[gu64_perm(Is)].contiguous()
        sh_h = torch.zeros(T, Is, device=dev, dtype=torch.bfloat16)
        sh_part = torch.zeros(Is // 128 * 8 * ((shT + 7) // 8 * 8) * 256 if wide else
                              Is // 64 * 4 * 128 * ((shT + 15) // 16 * 16), device=dev)
        sh_out = torch.zeros(shT, H, device=dev, dtype=torch.bfloat16)
        sh = dict(sh_inter=Is, sh_x=P(x), sh_x_rows=T, sh_T=shT, sh_gu=P(sgu), sh_dn=P(wsd), sh_h=P(sh_h),
                  sh_h_rows=T, sh_part=P(sh_part), sh_y=P(sh_out) if shT != T else P(y[T * topk:]), sh_ldy=H)

    trb = torch.zeros(SMS, ops.moe_fp4_trace_slots, device=dev, dtype=torch.int64) if trace else None

    def launch(tb=None):
        ops.moe_fp4_fused(P(act), P(na), P(off), P(rsrc), P(xq), P(xs), T, P(q13), P(s13), P(a13), P(q2),
                          P(s2), P(a2), P(hq), P(hsa), hrows, P(y), P(ctr), H, Il, n, 10.0, gs2, T, SMS, S(),
                          bf16=bf16, trace=P(tb) if tb is not None else 0, wide=wide, **sh)
    launch()
    torch.cuda.synchronize()
    # (the counters: the header's other words and the buffer of the next launch are zero)
    par, hdr, sz = int(ctr[0]) & 1, ops.moe_fp4_ctr_hdr, ops.moe_fp4_ctr_buf
    ok = bool((ctr[1:hdr] == 0).all()) and bool((ctr[hdr + par * sz:hdr + (par + 1) * sz] == 0).all())
    pos_h, ids_h = pos.cpu().view(T, K1), ids.cpu()
    rows, ref = [], []
    for t in range(T):
        for s in range(K1):
            e, p = ids_h[t, s].item(), pos_h[t, s].item()
            if e == E:
                ok &= p == T * topk + t
                continue
            if not (lo <= e < lo + n):
                ok &= p == -1
                continue
            g = e - lo
            h = ((xrows[t] @ d13[g].T)).to(torch.bfloat16).float()
            a = swiglu_ref(h, Il)
            if not bf16:
                a = ref_quant(a[None], gs2)[0]
            rows.append(p)
            ref.append(a @ d2[g].T)
    tag = (f"T={T} E={E} ep={ep} H={H} Il={Il}{' bf16' if bf16 else ''}{f' Is={Is}' if Is else ''}"
           f"{f' shT={shT}' if shT != T else ''}{' wide' if wide else ''}")
    print(f"{'OK ' if ok else 'BAD'} moe_fp4_fused {tag}: pair rows, counters restored")
    if rows:
        rr = torch.tensor(rows, device=dev, dtype=torch.long)
        ok &= report(f"moe_fp4_fused {tag}", y[rr], torch.stack(ref), 3e-2 if not bf16 else 1e-2)
    if Is:
        hs = swiglu_ref((x[:shT].float() @ wsg.float().T).to(torch.bfloat16).float(), Is)
        ok &= report(f"moe_fp4_fused {tag} shared h", sh_h[:shT], hs, 1e-2)
        out = sh_out if shT != T else y[T * topk:T * topk + T]
        ok &= report(f"moe_fp4_fused {tag} shared out", out, hs @ wsd.float().T, 1e-2)
    if timing:
        for _ in range(3):
            launch()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            launch()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 20
        items = int(na.item())
        per = 3 * H * Il * (2 if bf16 else 0.5 + 1 / 16)
        wbytes = (int((off[1:n + 1] - off[:n] > 0).sum().item())) * per + 3 * H * Is * 2
        print(f"   {tag}: {dt * 1e6:.1f} us/launch, {items} items, {wbytes / dt / 1e12:.2f} TB/s of expert weights")
    if trace:
        for _ in range(3):
            launch()
        trb.zero_()
        launch(trb)
        torch.cuda.synchronize()
        analyze_trace(trb, wide)
    return ok


def test_fused(timing):
    ok = True
    for T, E, ep, er, H, Il in [(1, 64, 4, 1, 1024, 512), (4, 64, 4, 0, 1024, 512), (12, 64, 4, 3, 2048, 512),
                                (16, 288, 4, 2, 4096, 2048), (32, 288, 4, 1, 4096, 2048), (4, 288, 4, 0, 4096, 2048),
                                (24, 64, 1, 0, 1024, 256), (64, 288, 4, 1, 4096, 2048), (128, 288, 4, 3, 4096, 2048),
                                (100, 64, 1, 0, 1024, 512)]:
        ok &= run_fused(T, E, ep, er, H, Il, timing and H == 4096)
    # the shared expert in the same launch (TP: 512 features per rank; attention DP: 2048)
    for T, E, ep, er, H, Il, Is in [(1, 64, 4, 1, 1024, 512, 256), (4, 288, 4, 0, 4096, 2048, 512),
                                    (16, 288, 4, 2, 4096, 2048, 512), (32, 288, 4, 1, 4096, 2048, 2048),
                                    (100, 64, 1, 0, 1024, 512, 512), (128, 288, 4, 3, 4096, 2048, 2048)]:
        ok &= run_fused(T, E, ep, er, H, Il, timing and H == 4096, Is=Is)
    # the wide variant (activations as M, 256 weight rows as N), with and without the shared expert
    for T, E, ep, er, H, Il, Is in [(1, 64, 4, 1, 1024, 512, 256), (4, 288, 4, 0, 4096, 2048, 512),
                                    (12, 64, 4, 3, 2048, 512, 0), (16, 288, 4, 2, 4096, 2048, 512),
                                    (32, 288, 4, 1, 4096, 2048, 2048), (24, 64, 1, 0, 1024, 256, 0),
                                    (64, 288, 4, 1, 4096, 2048, 512), (100, 64, 1, 0, 1024, 512, 512),
                                    (128, 288, 4, 3, 4096, 2048, 2048)]:
        ok &= run_fused(T, E, ep, er, H, Il, timing and H == 4096, Is=Is, wide=True)
    # MoE tensor parallelism (ep 1, the TP4 slice Il = 512): down units of 2 x 128 rows (GLM_MOE_TP_RB)
    for T, E, H, Is in [(1, 288, 4096, 512), (4, 288, 4096, 512), (8, 64, 1024, 0), (16, 288, 4096, 512),
                        (24, 288, 4096, 0), (32, 288, 4096, 512), (5, 64, 2048, 256)]:
        ok &= run_fused(T, E, 1, 0, H, 512, timing and H == 4096, Is=Is)
    # attention DP: the routed rows of every rank, the shared expert of this rank's tokens
    for T, shT, wide in [(128, 32, True), (128, 32, False), (100, 7, True), (64, 16, False), (96, 1, True)]:
        ok &= run_fused(T, 288, 4, 1, 4096, 2048, False, Is=2048, wide=wide, shT=shT)
    # BF16 routed experts (the MTP layer)
    for T, E, ep, er, H, Il, Is in [(1, 64, 4, 1, 1024, 512, 0), (4, 288, 4, 0, 4096, 2048, 512),
                                    (12, 64, 4, 3, 2048, 512, 256), (32, 288, 4, 1, 4096, 2048, 0),
                                    (100, 64, 1, 0, 1024, 512, 512)]:
        ok &= run_fused(T, E, ep, er, H, Il, timing and H == 4096, bf16=True, Is=Is)
    return ok


if __name__ == "__main__":
    timing = "--time" in sys.argv
    if "--trace" in sys.argv:
        # the decode shapes: TP4 + EP4 B1 / B4 / B8 (T = 4 / 16 / 32 with MTP3), attention DP C32
        wide = "--wide" in sys.argv
        for T, Is in ((4, 512), (16, 512), (32, 512), (64, 512), (128, 2048)):
            run_fused(T, 288, 4, 0, 4096, 2048, True, Is=Is, trace=True, wide=wide)
        sys.exit(0)
    results = [test_probe(), test_fused(timing)]
    print("ALL OK" if all(results) else "FAILURES")
    sys.exit(0 if all(results) else 1)
