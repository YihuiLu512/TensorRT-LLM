import os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5
x = torch.randn(33, 4096, device="cuda", dtype=torch.bfloat16) * 3
q = torch.empty(33, 4096, device="cuda", dtype=torch.float8_e4m3fn)
s = torch.empty(33, 32, device="cuda", dtype=torch.float32)
_glm5.ops.quant_fp8_1x128(q.data_ptr(), s.data_ptr(), x.data_ptr(), 4096, 33, 4096, False, torch.cuda.current_stream().cuda_stream)
xf = x.float().view(33, 32, 128)
amax = xf.abs().amax(-1, keepdim=True).clamp(min=1e-12)
scale = amax / 448.0
qr = (xf / scale).to(torch.float8_e4m3fn).view(33, 4096)
print("scale equal:", torch.equal(scale.view(33, 32), s))
d = (q.view(torch.uint8) != qr.view(torch.uint8))
print("fp8 code mismatches:", d.sum().item(), "of", d.numel())
if d.any():
    i = d.nonzero()[0]
    v = (xf.view(33, 4096) / scale.repeat_interleave(128, 1).view(33,4096))[i[0], i[1]].item()
    print("example value", v, "mine", q[i[0], i[1]].float().item(), "torch", qr[i[0], i[1]].float().item())
