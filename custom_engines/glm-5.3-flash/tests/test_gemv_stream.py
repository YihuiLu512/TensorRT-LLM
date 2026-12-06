"""gemv_stream (partly preloaded / L2-prefetched bf16 GEMV for decode rows) vs an fp32 torch reference and
cuBLAS bf16: KDA in_proj (6416 x 4096), MTP eh_proj (1024 x 8192), KDA o_proj / idx_wq at 9-16 rows; M = 1..16.
Not bitwise any other kernel (k-slices per warp interleave over the chunks): relative error vs fp32 at the
level of cuBLAS's. Usage: test_gemv_stream.py [--time]"""
import os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["GLM5_PKG_DIR"], "glm5_serve") if os.environ.get("GLM5_PKG_DIR")
                else os.path.join(ROOT, "python", "glm5_serve"))
import _glm5  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ops import P, S  # noqa: E402
ops = _glm5.ops
torch.manual_seed(0)
ok = True
for (N, K) in ((6416, 4096), (1024, 8192), (4096, 2048), (4096, 1536), (288, 4096)):
    W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    for M in (1, 2, 4, 5, 8, 12, 16):
        if not ops.gemv_stream_fits(M, N, K, 116):
            print(f"skip N={N} K={K} M={M} (not supported)"); continue
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        for f32 in (False, True):
            D = torch.zeros(M, N, device="cuda", dtype=torch.float32 if f32 else torch.bfloat16)
            ops.gemv_stream(P(A), K, P(W), K, P(D), N, f32, M, N, K, 116, S())
            D2 = torch.zeros_like(D)
            ops.gemv_stream(P(A), K, P(W), K, P(D2), N, f32, M, N, K, 116, S())
            torch.cuda.synchronize()
            ref = A.float() @ W.float().t()
            cub = (A @ W.t()).float()
            e = ((D.float() - ref).norm() / ref.norm()).item()
            ec = ((cub - ref).norm() / ref.norm()).item()
            det = torch.equal(D, D2)
            good = det and e <= max(2 * ec, 1e-5) + (4e-3 if not f32 else 0)
            ok &= good
            print(f"{'OK ' if good else 'BAD'} N={N:5d} K={K:5d} M={M:2d} f32={int(f32)}: rel err {e:.2e} "
                  f"(cuBLAS bf16 {ec:.2e}) deterministic {det}", flush=True)
print("ALL OK" if ok else "FAILURES")
