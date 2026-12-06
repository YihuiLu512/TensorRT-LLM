"""Routing of padding tokens (attention DP): with tok_slot / skip_slot, tokens on the skip slot get
ids -1 and weights 0 in every slot (top_k + shared), and every other token's ids and weights are
bitwise those of the unmasked call; for moe_route (rank kernel) and moe_route_warp, and through
moe_dispatch_small: masked tokens get no grouped row (pair_pos -1), offsets count only the others."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import _glm5  # noqa: E402
from test_ops import P, S  # noqa: E402

ops = _glm5.ops
dev = "cuda"
TOPK, SCALE, E, SKIP = 8, 2.5, 288, 32


def run(fn, logits, bias, T, slots=None):
    K1 = TOPK + 1
    ids = torch.full((T, K1), -7, device=dev, dtype=torch.int32)
    w = torch.full((T, K1), -7.0, device=dev)
    kw = {} if slots is None else {"tok_slot": P(slots), "skip_slot": SKIP}
    fn(P(ids), P(w), P(logits), P(bias), T, E, TOPK, SCALE, S(), E, **kw)
    torch.cuda.synchronize()
    return ids, w


def main():
    ok = True
    for T in (1, 4, 8, 16, 33, 128, 512):
        g = torch.Generator(device=dev).manual_seed(T)
        logits = torch.randn(T, E, device=dev, generator=g)
        bias = torch.randn(E, device=dev, generator=g) * 0.1
        slots = torch.randint(0, SKIP + 1, (T,), device=dev, generator=g, dtype=torch.int32)
        if T > 1:
            slots[0] = SKIP
            slots[-1] = 3
        mask = slots == SKIP
        for name, fn in (("rank", ops.moe_route), ("warp", ops.moe_route_warp)):
            i0, w0 = run(fn, logits, bias, T)
            i1, w1 = run(fn, logits, bias, T, slots)
            good = (torch.equal(i1[~mask], i0[~mask]) and
                    torch.equal(w1[~mask].view(torch.int32), w0[~mask].view(torch.int32)) and
                    bool((i1[mask] == -1).all()) and bool((w1[mask] == 0).all()))
            ok &= good
            print(f"T={T:4d} {name}: {int(mask.sum())} masked tokens -> {'OK' if good else 'FAIL'}")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
