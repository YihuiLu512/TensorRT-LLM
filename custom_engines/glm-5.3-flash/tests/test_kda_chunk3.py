"""Chunked KDA prefill v3 (BF16 prep + fused scan) vs the token-recurrent kernel and vs the TF32
tensor-core path: multi-sequence, partial chunks, with and without initial state; heads 8 / 16 / 64."""
import os, sys
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "glm5_serve"))
import _glm5
from test_ops import P, S, report
ops = _glm5.ops
dev = "cuda"
D = 128
ok = True


def case(H, lens, has, seed=0):
    global ok
    torch.manual_seed(seed)
    HD = H * D
    B = len(lens)
    T = sum(lens)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
    qkv = (torch.randn(T, 3 * HD, device=dev) * 0.5).to(torch.bfloat16)
    beta = (torch.randn(T, H + 7, device=dev)).to(torch.bfloat16)   # ld_beta = H + 7
    g1 = (torch.randn(T, HD, device=dev) * 2).to(torch.bfloat16)
    a_log = torch.randn(H, device=dev) * 0.5
    dt_bias = torch.randn(HD, device=dev) * 0.5
    slots = torch.arange(B, dtype=torch.int32, device=dev)
    st0 = torch.randn(B, H, D, D, device=dev) * 0.1
    chunks, seq_chunks = [], [0]
    for b in range(B):
        for t in range(int(cu[b]), int(cu[b + 1]), 64):
            chunks.append((t, min(64, int(cu[b + 1]) - t)))
        seq_chunks.append(len(chunks))
    chunks_t = torch.tensor(chunks, dtype=torch.int32, device=dev)
    seqc = torch.tensor(seq_chunks, dtype=torch.int32, device=dev)
    cu_d = cu.to(dev)
    hs = torch.tensor(has, dtype=torch.int32, device=dev)
    scratch = torch.empty(ops.kda_chunk_scratch_floats(len(chunks), H), device=dev)
    outs = {}
    for name, impl in (("ref", None), ("tc", 4), ("v3", 3)):
        o = torch.empty(T, HD, device=dev, dtype=torch.bfloat16)
        s = st0.clone()
        if impl is None:
            ops.kda_recurrent(P(o), P(qkv), P(beta), H + 7, P(g1), P(a_log), P(dt_bias), P(s), P(cu_d),
                              P(slots), P(hs), B, H, D, -5.0, S())
        else:
            ops.kda_chunked(P(o), P(qkv), P(beta), H + 7, P(g1), P(a_log), P(dt_bias), P(s), P(cu_d),
                            P(slots), P(hs), P(chunks_t), P(seqc), len(chunks), P(scratch), B, H, D,
                            -5.0, S(), impl=impl)
        torch.cuda.synchronize()
        outs[name] = (o, s)
    (o_ref, s_ref), (o_tc, s_tc), (o_v3, s_v3) = outs["ref"], outs["tc"], outs["v3"]
    for b in range(B):
        a, e = int(cu[b]), int(cu[b + 1])
        tag = f"H{H} seq{b} len={lens[b]} has_state={has[b]}"
        ok &= report(f"v3 out vs ref {tag}", o_v3[a:e], o_ref[a:e], 1e-2)
        ok &= report(f"v3 state vs ref {tag}", s_v3[b], s_ref[b], 5e-3)
        report(f"   (tc out vs ref {tag})", o_tc[a:e], o_ref[a:e], 1e-2)
        report(f"   (tc state vs ref {tag})", s_tc[b], s_ref[b], 5e-3)


case(8, [1, 63, 64, 65, 300, 1000], [0, 1, 0, 1, 1, 0])
case(16, [4096], [1], seed=1)
case(64, [700, 1300], [1, 0], seed=2)
print("ALL OK" if ok else "FAILURES")


def snap_case(H=8, lens=(300, 1000), has=(1, 0), snap_chunks=(1, 4, 9, 18), seed=3):
    """Prefix-reuse snapshots: the fp32 initial state of the listed chunks (as kda_snapshot reads them)."""
    global ok
    torch.manual_seed(seed)
    HD = H * D
    B = len(lens)
    T = sum(lens)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32)
    qkv = (torch.randn(T, 3 * HD, device=dev) * 0.5).to(torch.bfloat16)
    beta = torch.randn(T, H, device=dev).to(torch.bfloat16)
    g1 = (torch.randn(T, HD, device=dev) * 2).to(torch.bfloat16)
    a_log = torch.randn(H, device=dev) * 0.5
    dt_bias = torch.randn(HD, device=dev) * 0.5
    slots = torch.arange(B, dtype=torch.int32, device=dev)
    st0 = torch.randn(B, H, D, D, device=dev) * 0.1
    chunks, seq_chunks = [], [0]
    for b in range(B):
        for t in range(int(cu[b]), int(cu[b + 1]), 64):
            chunks.append((t, min(64, int(cu[b + 1]) - t)))
        seq_chunks.append(len(chunks))
    chunks_t = torch.tensor(chunks, dtype=torch.int32, device=dev)
    seqc = torch.tensor(seq_chunks, dtype=torch.int32, device=dev)
    snaps = torch.tensor([(c, 0, 0, -1) for c in snap_chunks], dtype=torch.int32, device=dev)
    res = {}
    for name, impl in (("tc", 4), ("v3", 3)):
        # (kda_chunk_states_offset follows this process's GLM_KDA_V3: v3 by default; the TF32 path's
        # states are read at its own offset below)
        scratch = torch.zeros(ops.kda_chunk_scratch_floats(len(chunks), H), device=dev)
        o = torch.empty(T, HD, device=dev, dtype=torch.bfloat16)
        s = st0.clone()
        ops.kda_chunked(P(o), P(qkv), P(beta), H, P(g1), P(a_log), P(dt_bias), P(s), P(cu.to(dev)),
                        P(slots), P(torch.tensor(has, dtype=torch.int32, device=dev)), P(chunks_t),
                        P(seqc), len(chunks), P(scratch), B, H, D, -5.0, S(), impl=impl,
                        snaps=P(snaps), n_snaps=len(snap_chunks))
        torch.cuda.synchronize()
        res[name] = scratch
    nc = len(chunks)
    o3 = ops.kda_chunk_states_offset(nc, H)            # v3 (this process's default)
    otc = nc * H * (64 * 128 + 128 + (3 * 64 * 128 + 64 * 64 + 64 * 128) // 2)  # TF32 compact blocks (kBlkC)
    for c in snap_chunks:
        a3 = res["v3"][o3 + c * H * D * D:o3 + (c + 1) * H * D * D]
        atc = res["tc"][otc + c * H * D * D:otc + (c + 1) * H * D * D]
        ok &= report(f"snapshot state chunk {c} (v3 vs tc)", a3, atc, 5e-3)


if os.environ.get("GLM_KDA_V3", "1") != "0":
    snap_case()
    print("ALL OK" if ok else "FAILURES")
