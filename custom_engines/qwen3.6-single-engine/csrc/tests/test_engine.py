"""Engine glue kernels (csrc/common/engine.cu): torch references at the engine's shapes plus edge cases.

Run on a GPU node:  cd csrc/tests && python -m pytest -q test_engine.py
"""
import pytest
import torch

from q36k import engine, ptr, stream

DEV = "cuda"


def i32(x):
    return torch.as_tensor(x, dtype=torch.int32, device=DEV)


@pytest.mark.parametrize("nd,npl,k", [(0, 3, 4), (1, 0, 4), (76, 2, 4), (160, 5, 4), (7, 1, 1), (9, 2, 2)])
@pytest.mark.parametrize("window", [False, True])
def test_mtp_meta(nd, npl, k, window):
    g = torch.Generator().manual_seed(nd * 31 + npl + k)
    q = k + 1
    steps = k - 1
    bs = nd + npl
    out = torch.randint(0, 248320, (max(nd, 1), q), generator=g, dtype=torch.int32)
    nout = torch.randint(1, q + 1, (max(nd, 1),), generator=g, dtype=torch.int32)
    pos0 = torch.randint(0, 200000, (max(nd, 1),), generator=g, dtype=torch.int32)
    out_p = torch.randint(0, 248320, (max(npl, 1),), generator=g, dtype=torch.int32)
    rows = nd * q + 3 * npl + 5
    ids0 = torch.randint(0, 248320, (rows,), generator=g, dtype=torch.int32)
    pl_rows = (nd * q + 3 * torch.arange(npl, dtype=torch.int32) + 2) if npl else torch.zeros(1, dtype=torch.int32)
    # host-uploaded draft KV of the prompt-finishing sequences; decode ones are overwritten
    step_kv0 = torch.randint(1, 200000, (max(steps * bs, 1),), generator=g, dtype=torch.int32)
    kv_off = torch.randint(0, 1000, (max(bs, 1),), generator=g, dtype=torch.int32) * 128
    d_ids, d_last = i32(ids0), i32(torch.zeros(max(bs, 1)))
    d_pos, d_kv = i32(torch.zeros(max(steps * bs, 1))), i32(step_kv0)
    d_win = i32(torch.full((max(steps * bs, 1),), -7)) if window else None
    # keep every device input referenced until the kernel ran (a temporary's memory is reused at once)
    d_in = [i32(x) for x in (out, nout, pos0, pl_rows, out_p, kv_off)]
    d_out, d_nout, d_pos0, d_pl, d_outp, d_off = d_in
    engine.mtp_meta(ids=ptr(d_ids), last_rows=ptr(d_last), step_pos=ptr(d_pos), step_kv=ptr(d_kv),
                    step_kv_win=ptr(d_win), ld_step=bs, out_tokens=ptr(d_out), ld_out_tokens=q, num_out=ptr(d_nout),
                    prefill_tokens=ptr(d_outp), pos0=ptr(d_pos0), prefill_rows=ptr(d_pl),
                    kv_off=ptr(d_off) if window else None, num_decodes=nd, q_len=q, num_prefills=npl,
                    num_steps=steps, stream=stream())
    torch.cuda.synchronize()
    ids, last, sp, skv = ids0.clone(), torch.zeros(max(bs, 1), dtype=torch.int32), torch.zeros_like(step_kv0), \
        step_kv0.clone()
    for b in range(nd):
        n = int(nout[b])
        for j in range(q):
            ids[b * q + j] = out[b, min(j, n - 1)]
        last[b] = b * q + n - 1
        for s in range(steps):
            p = int(pos0[b]) + n - 1 + s + 1
            sp[s * bs + b] = p
            skv[s * bs + b] = p + 1
    for r in range(npl):
        ids[pl_rows[r]] = out_p[r]
    assert torch.equal(d_ids.cpu(), ids)
    assert torch.equal(d_last.cpu()[:nd], last[:nd])
    if steps:
        for s in range(steps):
            assert torch.equal(d_pos.cpu()[s * bs:s * bs + nd], sp[s * bs:s * bs + nd])
        assert torch.equal(d_kv.cpu(), skv)
    if window:
        want = torch.full_like(step_kv0, -7)
        for s in range(steps):
            for b in range(bs):
                want[s * bs + b] = skv[s * bs + b] - kv_off[b]
        assert torch.equal(d_win.cpu(), want)


@pytest.mark.parametrize(
    "nd,k,ld,slots",
    [(0, 4, 4, 8), (1, 4, 4, 1), (76, 4, 4, 160), (160, 4, 4, 160), (5, 1, 1, 9), (3, 0, 1, 4),
     (7, 4, 5, 12), (7, 5, 5, 12), (1, 3, 5, 2), (160, 5, 5, 160)],
)
def test_fill_store_drafts(nd, k, ld, slots):
    # slot_drafts rows hold ld >= k drafts (the engine's max draft count); a step verifies / stores the first k.
    g = torch.Generator().manual_seed(nd + 7 * k + 31 * ld)
    q = k + 1
    slot_ids = torch.randperm(slots, generator=g)[:nd].to(torch.int32) if nd else torch.zeros(1, dtype=torch.int32)
    table = torch.randint(0, 248320, (slots, max(ld, 1)), generator=g, dtype=torch.int32)
    ids0 = torch.randint(0, 248320, (max(nd * q, 1) + 3,), generator=g, dtype=torch.int32)
    d_ids, d_table = i32(ids0), i32(table)
    d_slots = i32(slot_ids)
    engine.fill_drafts(ids=ptr(d_ids), slot_drafts=ptr(d_table), ld_slot_drafts=max(ld, 1), slots=ptr(d_slots),
                       num_decodes=nd, q_len=q, stream=stream())
    torch.cuda.synchronize()
    want = ids0.clone()
    for b in range(nd):
        for j in range(k):
            want[b * q + 1 + j] = table[slot_ids[b], j]
    assert torch.equal(d_ids.cpu(), want)

    drafts = torch.randint(0, 248320, (max(k * nd, 1),), generator=g, dtype=torch.int32)
    d_drafts = i32(drafts)
    engine.store_drafts(slot_drafts=ptr(d_table), ld_slot_drafts=max(ld, 1), drafts=ptr(d_drafts), slots=ptr(d_slots),
                        num_seqs=nd, num_drafts=k, stream=stream())
    torch.cuda.synchronize()
    want = table.clone()
    for b in range(nd):
        for j in range(k):
            want[slot_ids[b], j] = drafts[j * nd + b]
    assert torch.equal(d_table.cpu(), want)
