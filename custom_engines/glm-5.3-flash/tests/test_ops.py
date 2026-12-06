"""Unit tests of the engine's kernels against PyTorch references (run on 1 GPU)."""

import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "reference"))
import _glm5  # noqa: E402
from ref_model import HC, fake_quant_act, rmsnorm, swiglu_clamp  # noqa: E402

ops = _glm5.ops
dev = "cuda"
torch.manual_seed(0)


def P(t):
    return t.data_ptr()


def S():
    return torch.cuda.current_stream().cuda_stream


def report(name, a, b, tol):
    a = a.float()
    b = b.float()
    err = (a - b).abs().max().item()
    rel = ((a - b).norm() / (b.norm() + 1e-12)).item()
    ok = rel < tol
    print(f"{'OK ' if ok else 'BAD'} {name}: max_abs={err:.3e} rel={rel:.3e}")
    return ok


def test_rmsnorm():
    x = torch.randn(37, 4096, device=dev, dtype=torch.bfloat16)
    w = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    ops.rmsnorm(P(out), 4096, P(x), 4096, P(w), 37, 4096, 1e-5, S())
    return report("rmsnorm", out, rmsnorm(x, w, 1e-5), 1e-2)


def test_quant():
    x = torch.randn(33, 4096, device=dev, dtype=torch.bfloat16) * 3
    q = torch.empty(33, 4096, device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty(33, 32, device=dev, dtype=torch.float32)
    ops.quant_fp8_1x128(P(q), P(s), P(x), 4096, 33, 4096, False, S())
    deq = (q.float().view(33, 32, 128) * s.unsqueeze(-1)).view(33, 4096)
    ref = fake_quant_act(x)
    nbad = ((deq - ref.float()).abs() > 1e-6).sum().item()
    print(f"    quant mismatches: {nbad} / {deq.numel()}")
    return report("quant_fp8_1x128", deq, ref, 1e-2)


def test_swiglu():
    gu = torch.randn(19, 2 * 512, device=dev, dtype=torch.bfloat16) * 6
    q = torch.empty(19, 512, device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty(19, 4, device=dev, dtype=torch.float32)
    ops.swiglu_quant_fp8(P(q), P(s), P(gu), 19, 512, 10.0, False, S())
    deq = (q.float().view(19, 4, 128) * s.unsqueeze(-1)).view(19, 512)
    ref = fake_quant_act(swiglu_clamp(gu[:, :512], gu[:, 512:], 10.0))
    ok1 = report("swiglu_quant_fp8", deq, ref, 1e-2)
    out = torch.empty(19, 512, device=dev, dtype=torch.bfloat16)
    ops.swiglu_bf16(P(out), P(gu), 19, 512, 10.0, S())
    ok2 = report("swiglu_bf16", out, swiglu_clamp(gu[:, :512], gu[:, 512:], 10.0), 1e-2)
    return ok1 and ok2


def test_gemm_bf16(g):
    ok = True
    for M, N, K in [(1, 3336, 4096), (77, 288, 4096), (1024, 4096, 1536)]:
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
        for f32 in (False, True):
            c = torch.empty(M, N, device=dev, dtype=torch.float32 if f32 else torch.bfloat16)
            g.bf16(P(a), K, P(b), K, P(c), N, f32, M, N, K, S())
            ok &= report(f"gemm_bf16 {M}x{N}x{K} f32={f32}", c, a.float() @ b.float().t(), 1e-2)
    return ok


def test_gemm_fp8(g):
    ok = True
    ws = torch.empty(64 << 20, device=dev, dtype=torch.uint8)
    for M, N, K in [(1, 2048, 4096), (64, 4096, 2048), (300, 16384, 1536), (5, 4096, 256),
                    (2000, 3072, 4096)]:
        w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn)
        sw = torch.rand(N // 128, K // 128, device=dev) * 0.01 + 0.001
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        mn = False
        q = torch.empty(M, K, device=dev, dtype=torch.float8_e4m3fn)
        sa = torch.empty((K // 128, M) if mn else (M, K // 128), device=dev, dtype=torch.float32)
        ops.quant_fp8_1x128(P(q), P(sa), P(x), K, M, K, mn, S())
        c = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        ops.fp8_gemm(P(q), P(sa), P(w), P(sw), P(c), N, M, N, K, P(ws), ws.numel(), S())
        wd = w.float() * sw.repeat_interleave(128, 0).repeat_interleave(128, 1)
        ref = fake_quant_act(x).float() @ wd.t()
        ok &= report(f"gemm_fp8_block {M}x{N}x{K} mn_major={mn}", c, ref, 1e-2)
    return ok


def test_gemm_batched(g):
    H, T, nope, lora = 16, 37, 256, 512
    q = torch.randn(T, H, nope, device=dev, dtype=torch.bfloat16)
    wk = torch.randn(H, nope, lora, device=dev, dtype=torch.bfloat16) * 0.05
    out = torch.empty(T, H, lora, device=dev, dtype=torch.bfloat16)
    # out[t, h] = q[t, h] @ wk[h]   (B_b stored [K, N])
    g.bf16_batched(P(q), H * nope, nope, P(wk), lora, nope * lora, False, P(out), H * lora, lora,
                   T, lora, nope, H, S())
    ref = torch.einsum("thn,hnl->thl", q.float(), wk.float())
    ok1 = report("gemm_bf16_batched NN", out, ref, 1e-2)
    wv = torch.randn(H, 256, lora, device=dev, dtype=torch.bfloat16) * 0.05
    o = torch.empty(T, H, 256, device=dev, dtype=torch.bfloat16)
    # o[t, h] = out[t, h] @ wv[h]^T   (B_b stored [N, K])
    g.bf16_batched(P(out), H * lora, lora, P(wv), lora, 256 * lora, True, P(o), H * 256, 256, T,
                   256, lora, H, S())
    ref2 = torch.einsum("thl,hvl->thv", out.float(), wv.float())
    ok2 = report("gemm_bf16_batched NT", o, ref2, 1e-2)
    return ok1 and ok2


class FakeCk:
    def __init__(self, d):
        self.d = d

    def get(self, name, device):
        return self.d[name].to(device)


def test_mhc(g):
    T, hidden, n = 29, 4096, 4
    fn = (torch.randn(24, n * hidden, device=dev) * 0.02).to(torch.bfloat16)
    base = torch.randn(24, device=dev) * 0.5
    scale = torch.rand(3, device=dev) + 0.5

    class C:
        hc_mult, rms_eps, hc_eps, hc_iters = 4, 1e-5, 1e-6, 20

    hc = HC(FakeCk({"x_fn": fn, "x_base": base, "x_scale": scale}), "x", C, dev)
    res = torch.randn(T, n, hidden, device=dev, dtype=torch.bfloat16)
    norm_w = torch.randn(hidden, device=dev, dtype=torch.bfloat16)
    mixes = torch.empty(T, 24, device=dev, dtype=torch.float32)
    g.bf16(P(res), n * hidden, P(fn), n * hidden, P(mixes), 24, True, T, 24, n * hidden, S())
    post = torch.empty(T, n, device=dev)
    comb = torch.empty(T, n, n, device=dev)
    x = torch.empty(T, hidden, device=dev, dtype=torch.bfloat16)
    ops.mhc_pre_apply(P(post), P(comb), P(x), P(res), P(mixes), P(base), P(scale), P(norm_w), T,
                      hidden, n, 1e-5, 1e-6, 20, 2.0, 1e-5, S())
    rpost, rcomb, rx = hc.pre(res)
    ok = report("mhc post", post, rpost, 1e-4)
    ok &= report("mhc comb", comb, rcomb, 1e-4)
    ok &= report("mhc x", x, rmsnorm(rx, norm_w, 1e-5), 1e-2)
    y = torch.randn(T, hidden, device=dev, dtype=torch.bfloat16)
    ref = HC.post(y, res, rpost, rcomb)
    s2 = res.clone()
    ops.mhc_post(P(s2), P(y), P(post), P(comb), T, hidden, n, S())
    ok &= report("mhc post-mapping", s2, ref, 1e-2)
    head = torch.empty(T, hidden, device=dev, dtype=torch.bfloat16)
    ops.hc_head_norm(P(head), P(res), P(norm_w), T, hidden, n, 1e-5, S())
    ok &= report("hc_head_norm", head,
                 rmsnorm(res.float().mean(1).to(torch.bfloat16), norm_w, 1e-5), 1e-2)
    return ok


def test_mhc_fused():
    hidden, n = 4096, 4
    ok = True

    class C:
        hc_mult, rms_eps, hc_eps, hc_iters = 4, 1e-5, 1e-6, 20

    for T in (1, 5, 16, 40, 48, 100, 256):
        fn = (torch.randn(24, n * hidden, device=dev) * 0.02).to(torch.bfloat16)
        base = torch.randn(24, device=dev) * 0.5
        scale = torch.rand(3, device=dev) + 0.5
        hc = HC(FakeCk({"x_fn": fn, "x_base": base, "x_scale": scale}), "x", C, dev)
        res = torch.randn(T, n, hidden, device=dev, dtype=torch.bfloat16)
        norm_w = torch.randn(hidden, device=dev, dtype=torch.bfloat16)
        y = torch.randn(T, hidden, device=dev, dtype=torch.bfloat16)
        post0 = torch.rand(T, n, device=dev) * 2
        comb0 = torch.softmax(torch.randn(T, n, n, device=dev), -1)
        ref_res = HC.post(y, res, post0, comb0)
        rpost, rcomb, rx = hc.pre(ref_res)
        s = res.clone()
        post, comb = post0.clone(), comb0.clone()
        x = torch.empty(T, hidden, device=dev, dtype=torch.bfloat16)
        partial = torch.empty(T * 16 * 32, device=dev)
        counter = torch.zeros(T, device=dev, dtype=torch.int32)
        for rep in range(2):  # second call: pre-mapping only (and the counter reset)
            if rep == 1:
                s = ref_res.clone()
            xq = torch.empty(T, hidden, device=dev, dtype=torch.float8_e4m3fn)
            xs = torch.empty(T, hidden // 128, device=dev)
            ops.mhc_fused(P(s), P(y) if rep == 0 else 0, P(post), P(comb), P(x), P(fn), P(base),
                          P(scale), P(norm_w), P(partial), P(counter), T, hidden, n, 1e-5, 1e-6,
                          20, 2.0, 1e-5, S(), xq=P(xq), xs=P(xs))
            q2 = torch.empty_like(xq); s2 = torch.empty_like(xs)
            ops.quant_fp8_1x128(P(q2), P(s2), P(x), hidden, T, hidden, False, S())
            same = torch.equal(q2.view(torch.uint8), xq.view(torch.uint8)) and torch.equal(s2, xs)
            print(f"{'OK ' if same else 'BAD'} mhc_fused T={T} fp8 output matches quant kernel")
            ok &= same
            ok &= report(f"mhc_fused T={T} rep={rep} streams", s, ref_res, 1e-2)
            # pre-mapping checked against the reference applied to the kernel's own streams
            rpost, rcomb, rx = hc.pre(s)
            ok &= report(f"mhc_fused T={T} rep={rep} post", post, rpost, 1e-4)
            ok &= report(f"mhc_fused T={T} rep={rep} comb", comb, rcomb, 1e-4)
            ok &= report(f"mhc_fused T={T} rep={rep} x", x, rmsnorm(rx, norm_w, 1e-5), 1e-2)
    return ok


def test_embed():
    V, hidden, T = 1000, 4096, 13
    e = torch.randn(V, hidden, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, V, (T,), device=dev, dtype=torch.int32)
    s = torch.empty(T, 4, hidden, device=dev, dtype=torch.bfloat16)
    ops.embed_streams(P(s), P(e), P(ids), T, hidden, 4, S())
    return report("embed_streams", s, e[ids.long()].unsqueeze(1).expand(-1, 4, -1), 1e-6)


if __name__ == "__main__":
    g = ops.Gemm()
    results = [test_rmsnorm(), test_quant(), test_swiglu(), test_embed(), test_gemm_bf16(g),
               test_gemm_batched(g), test_mhc(g), test_mhc_fused(), test_gemm_fp8(g)]
    torch.cuda.synchronize()
    print("ALL OK" if all(results) else "FAILURES")
