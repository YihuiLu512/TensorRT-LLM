"""misc area tests: torch references at real shapes (hidden 2048, vocab 248320) plus edge cases.

Run on a GPU node:  cd csrc/tests && python -m pytest -q test_misc.py
"""
import pytest
import torch

from q36k import InvalidArgError, misc, preload_kernels, ptr, stream

H, V, EPS = 2048, 248320, 1e-6
DEV = "cuda"
# misc.cu switches the row kernels and the embedding/gather copy to their large-T layouts at kLargeRows token rows;
# cover both sides of the switch, T=1, ragged counts (a partly filled last CTA) and a full 8192-token chunk.
LARGE_T = 1024
TOKENS = [1, 7, 640, LARGE_T - 1, LARGE_T, LARGE_T + 1, 4099, 8192]


def bf(*shape, scale=1.0):
    return (torch.randn(*shape, device=DEV) * scale).to(torch.bfloat16)


def gemma_norm_ref(x32, w):
    var = x32.pow(2).mean(-1, keepdim=True)
    return ((x32 * torch.rsqrt(var + EPS)) * (w.float() + 1.0)).to(torch.bfloat16)


def assert_bf16_close(out, ref, max_ulp_frac=1e-3):
    """Equal up to 1 bf16 ulp on a small fraction of elements (fp32 reduction order differs)."""
    o, r = out.float(), ref.float()
    diff = (o - r).abs()
    tol = r.abs() * 2.0**-7 + 1e-6
    assert bool((diff <= tol).all()), f"max diff {diff.max().item()}"
    frac = (o != r).float().mean().item()
    assert frac <= max_ulp_frac, f"{frac:.2e} of elements differ"


@pytest.fixture(scope="module")
def table():
    torch.manual_seed(0)
    return bf(V, H, scale=0.02)


@pytest.mark.parametrize("t", TOKENS)
def test_embedding(table, t):
    ids = torch.randint(0, V, (t,), device=DEV, dtype=torch.int32)
    ids[0] = V - 1
    out = torch.empty(t, 4096, dtype=torch.bfloat16, device=DEV)  # write into a column half (ld 4096)
    misc.embedding(ptr(out), 4096, ptr(table), ptr(ids), t, H, stream())
    torch.cuda.synchronize()
    assert torch.equal(out[:, :H], table[ids.long()])


@pytest.mark.parametrize("t", TOKENS)
def test_embedding_rmsnorm(table, t):
    ids = torch.randint(0, V, (t,), device=DEV, dtype=torch.int32)
    w = bf(H, scale=0.1)
    out = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    res = torch.empty(t, H, dtype=torch.bfloat16, device=DEV)
    misc.embedding_rmsnorm(ptr(out), H, ptr(res), H, table=ptr(table), w=ptr(w), ids=ptr(ids), num_tokens=t, hidden=H,
                           eps=EPS, stream=stream())
    torch.cuda.synchronize()
    assert torch.equal(res, table[ids.long()])
    assert_bf16_close(out, gemma_norm_ref(res.float(), w))


@pytest.mark.parametrize("t", TOKENS)
@pytest.mark.parametrize("hidden", [2048, 256, 4096, 8192, 1032])
def test_rmsnorm(t, hidden):
    x = bf(t, hidden, scale=3.0)
    w = bf(hidden, scale=0.1)
    out = torch.empty_like(x)
    misc.rmsnorm(ptr(out), hidden, ptr(x), hidden, ptr(w), t, hidden, EPS, stream())
    torch.cuda.synchronize()
    assert_bf16_close(out, gemma_norm_ref(x.float(), w))
    # in place
    x2 = x.clone()
    misc.rmsnorm(ptr(x2), hidden, ptr(x2), hidden, ptr(w), t, hidden, EPS, stream())
    torch.cuda.synchronize()
    assert torch.equal(x2, out)


def test_rmsnorm_strided():
    t = 33
    x = bf(t, 4096)
    w = bf(H, scale=0.1)
    out = torch.zeros(t, 4096, dtype=torch.bfloat16, device=DEV)
    misc.rmsnorm(ptr(out[:, H:]), 4096, ptr(x[:, H:]), 4096, ptr(w), t, H, EPS, stream())
    torch.cuda.synchronize()
    assert_bf16_close(out[:, H:], gemma_norm_ref(x[:, H:].float(), w))
    assert bool((out[:, :H] == 0).all())


def test_rmsnorm_invalid_args():
    x = bf(4, 2048)
    with pytest.raises(InvalidArgError):  # hidden % 8
        misc.rmsnorm(ptr(x), 2048, ptr(x), 2048, ptr(x), 4, 2044, EPS, stream())
    with pytest.raises(InvalidArgError):  # ld < hidden
        misc.rmsnorm(ptr(x), 1024, ptr(x), 2048, ptr(x), 4, 2048, EPS, stream())
    misc.rmsnorm(ptr(x), 2048, ptr(x), 2048, ptr(x), 0, 2048, EPS, stream())  # empty


@pytest.mark.parametrize("t", TOKENS)
def test_add_rmsnorm(t):
    x = bf(t, H, scale=2.0)
    r = bf(t, H, scale=8.0)
    w = bf(H, scale=0.1)
    s = x.float() + r.float()
    out = torch.empty_like(x)
    res = r.clone()
    misc.add_rmsnorm(ptr(out), H, ptr(res), H, ptr(x), H, ptr(w), t, H, EPS, stream())
    torch.cuda.synchronize()
    assert torch.equal(res, s.to(torch.bfloat16))
    assert_bf16_close(out, gemma_norm_ref(s, w))
    # out aliasing x
    x2, res2 = x.clone(), r.clone()
    misc.add_rmsnorm(ptr(x2), H, ptr(res2), H, ptr(x2), H, ptr(w), t, H, EPS, stream())
    torch.cuda.synchronize()
    assert torch.equal(x2, out) and torch.equal(res2, res)


@pytest.mark.parametrize("t", TOKENS)
@pytest.mark.parametrize("inter", [512, 8, 1024])
def test_silu_mul(t, inter):
    gu = bf(t, 2 * inter, scale=3.0)
    out = torch.empty(t, inter, dtype=torch.bfloat16, device=DEV)
    misc.silu_mul(ptr(out), inter, ptr(gu), 2 * inter, t, inter, stream())
    torch.cuda.synchronize()
    g, u = gu[:, :inter], gu[:, inter:]
    ref = torch.nn.functional.silu(g.float()).to(torch.bfloat16) * u  # bf16 * bf16 -> fp32 product rounded
    assert_bf16_close(out, ref)


def shared_ref(routed, shared, x, wg):
    """fp32 combine and the per-element bound of its change when g = bf16(dot) lands one bf16 ulp away
    (the kernel's fp32 dot sums in a different order): |d sigmoid| <= 0.25 * 2^-7 * |g|."""
    g = (x.float() @ wg.float()).to(torch.bfloat16).float()
    m = routed.float() + torch.sigmoid(g)[:, None] * shared.float()
    return m, 2.0**-9 * g.abs()[:, None] * shared.float().abs()


def assert_close_bound(out, ref, bound):
    diff = (out.float() - ref.float()).abs()
    tol = ref.float().abs() * 2.0**-7 + bound + 1e-6
    assert bool((diff <= tol).all()), f"max excess {(diff - tol).max().item()}"


@pytest.mark.parametrize("t", TOKENS)
def test_shared_combine(t):
    routed, shared, x = bf(t, H), bf(t, H), bf(t, H, scale=2.0)
    wg = bf(H, scale=0.05)
    out = torch.empty_like(routed)
    misc.shared_combine(ptr(out), H, ptr(routed), H, ptr(shared), H, ptr(x), H, ptr(wg), t, H, stream())
    torch.cuda.synchronize()
    m, bound = shared_ref(routed, shared, x, wg)
    assert_close_bound(out, m.to(torch.bfloat16), bound)
    # in place over routed
    r2 = routed.clone()
    misc.shared_combine(ptr(r2), H, ptr(r2), H, ptr(shared), H, ptr(x), H, ptr(wg), t, H, stream())
    torch.cuda.synchronize()
    assert torch.equal(r2, out)


@pytest.mark.parametrize("t", TOKENS)
def test_shared_combine_add_rmsnorm(t):
    routed, shared, x = bf(t, H), bf(t, H), bf(t, H, scale=2.0)
    r = bf(t, H, scale=8.0)
    wg, wn = bf(H, scale=0.05), bf(H, scale=0.1)
    m, bound = shared_ref(routed, shared, x, wg)
    s = m + r.float()
    out = torch.empty_like(routed)
    res = r.clone()
    misc.shared_combine_add_rmsnorm(ptr(out), H, ptr(res), H, ptr(routed), H, ptr(shared), H, ptr(x), H, ptr(wg),
                                    ptr(wn), t, H, EPS, stream())
    torch.cuda.synchronize()
    assert_close_bound(res, s.to(torch.bfloat16), bound)
    rstd = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS)
    assert_close_bound(out, gemma_norm_ref(s, wn), bound * rstd * (wn.float() + 1).abs() * 1.01)
    # out aliasing x
    x2, res2 = x.clone(), r.clone()
    misc.shared_combine_add_rmsnorm(ptr(x2), H, ptr(res2), H, ptr(routed), H, ptr(shared), H, ptr(x2), H, ptr(wg),
                                    ptr(wn), t, H, EPS, stream())
    torch.cuda.synchronize()
    assert torch.equal(x2, out) and torch.equal(res2, res)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("t", TOKENS)
def test_mtp_prep(table, t, indexed):
    ids = torch.randint(0, V, (t,), device=DEV, dtype=torch.int32)
    h = bf(t + 5, H, scale=2.0)
    rows = torch.randint(0, t + 5, (t,), device=DEV, dtype=torch.int32) if indexed else None
    we, wh = bf(H, scale=0.1), bf(H, scale=0.1)
    out = torch.empty(t, 2 * H, dtype=torch.bfloat16, device=DEV)
    misc.mtp_prep(ptr(out), 2 * H, h=ptr(h), ld_h=H, table=ptr(table), w_emb=ptr(we), w_hidden=ptr(wh), ids=ptr(ids),
                  h_rows=ptr(rows) if indexed else None, num_tokens=t, hidden=H, eps=EPS, stream=stream())
    torch.cuda.synchronize()
    hs = h[rows.long()] if indexed else h[:t]
    assert_bf16_close(out[:, :H], gemma_norm_ref(table[ids.long()].float(), we))
    assert_bf16_close(out[:, H:], gemma_norm_ref(hs.float(), wh))
    if indexed:  # bitwise the unindexed call on the gathered rows
        out2 = torch.empty_like(out)
        misc.mtp_prep(ptr(out2), 2 * H, h=ptr(hs.contiguous()), ld_h=H, table=ptr(table), w_emb=ptr(we),
                      w_hidden=ptr(wh), ids=ptr(ids), h_rows=None, num_tokens=t, hidden=H, eps=EPS, stream=stream())
        torch.cuda.synchronize()
        assert torch.equal(out, out2)


@pytest.mark.parametrize("rows", [1, 640, LARGE_T - 1, LARGE_T + 1, 8192])
@pytest.mark.parametrize("cols", [2048, 4096, 8])
def test_gather_rows(rows, cols):
    src = bf(9000, cols + 64)
    idx = torch.randint(0, 9000, (rows,), device=DEV, dtype=torch.int32)
    out = torch.empty(rows, cols, dtype=torch.bfloat16, device=DEV)
    misc.gather_rows(ptr(out), cols, ptr(src), cols + 64, ptr(idx), rows, cols, stream())
    torch.cuda.synchronize()
    assert torch.equal(out, src[idx.long(), :cols])


@pytest.mark.parametrize("rows", [1, 3, 640, LARGE_T + 1])
def test_gather_rows_batch(rows):
    """The MTP first pass's compaction: q8 rows (2048), qkv rows (9216, into the same buffer after the source rows)
    and residual rows (2048) with one index list in one launch; 1..4 gathers; invalid arguments."""
    t = rows + 37
    q8, res = bf(t, 2048), bf(t, 2048)
    big = bf(t + rows, 9216)
    big_in = big[:t].clone()
    idx = torch.randint(0, t, (rows,), device=DEV, dtype=torch.int32)
    q8_out, res_out, r8 = bf(rows, 2048), bf(rows, 2048), bf(rows, 8)
    g = [misc.Gather(ptr(q8_out), 2048, ptr(q8), 2048, 2048),
         misc.Gather(ptr(big[t:]), 9216, ptr(big), 9216, 9216),
         misc.Gather(ptr(res_out), 2048, ptr(res), 2048, 2048),
         misc.Gather(ptr(r8), 8, ptr(res), 2048, 8)]
    misc.gather_rows_batch(g[:3], ptr(idx), rows, stream())
    torch.cuda.synchronize()
    il = idx.long()
    assert torch.equal(q8_out, q8[il]) and torch.equal(big[t:], big_in[il]) and torch.equal(res_out, res[il])
    assert torch.equal(big[:t], big_in)
    misc.gather_rows_batch([g[3]], ptr(idx), rows, stream())
    torch.cuda.synchronize()
    assert torch.equal(r8, res[il, :8])
    q8_out.zero_()
    r8.zero_()
    misc.gather_rows_batch(g, ptr(idx), rows, stream())
    torch.cuda.synchronize()
    assert torch.equal(q8_out, q8[il]) and torch.equal(r8, res[il, :8])
    with pytest.raises(InvalidArgError):
        misc.gather_rows_batch([], ptr(idx), rows, stream())
    with pytest.raises(InvalidArgError):
        misc.gather_rows_batch(g + g[:1], ptr(idx), rows, stream())
    bad = [misc.Gather(ptr(res_out), 2048, ptr(res), 2048, 12)]  # cols % 8
    with pytest.raises(InvalidArgError):
        misc.gather_rows_batch(bad, ptr(idx), rows, stream())
    misc.gather_rows_batch(g[:3], ptr(idx), 0, stream())


@pytest.mark.parametrize("n", [1, 60, 255, 256, 257, 600])
def test_copy_batch(n):
    """GDN checkpoint restore pattern (1 MiB SSM + 48 KiB conv regions) plus ragged and empty regions, more than one
    launch's worth for n > 256 (misc.COPY_REGIONS_PER_LAUNCH); destinations in reverse order of the sources; bytes
    outside the destination regions stay untouched."""
    g = torch.Generator().manual_seed(n)
    sizes = [(1 << 20) if i % 2 == 0 else 48 * 1024 for i in range(n)]
    for i in range(0, n, 7):
        sizes[i] = 16 * int(torch.randint(0, 5000, (1,), generator=g))  # ragged, incl. 0
    total = sum(sizes) + 4096 * n
    src = torch.randint(0, 256, (total,), dtype=torch.uint8, device=DEV)
    dst = torch.zeros(total, dtype=torch.uint8, device=DEV)
    ref = dst.clone()
    soff, doff = [], [0] * n
    o = 0
    for s in sizes:
        soff.append(o + 16)
        o += s + 4096
    o = 0
    for i in reversed(range(n)):
        doff[i] = o + 32
        o += sizes[i] + 4096
    arr = []
    for i, s in enumerate(sizes):
        arr.append(misc.CopyRegion(dst.data_ptr() + doff[i], src.data_ptr() + soff[i], s))
        ref[doff[i]:doff[i] + s] = src[soff[i]:soff[i] + s]
    misc.copy_batch(arr, stream())
    torch.cuda.synchronize()
    assert torch.equal(dst, ref)


def test_copy_batch_invalid():
    buf = torch.zeros(1024, dtype=torch.uint8, device=DEV)
    bad = [misc.CopyRegion(buf.data_ptr() + 8, buf.data_ptr() + 512, 16)]  # misaligned dst
    with pytest.raises(InvalidArgError):
        misc.copy_batch(bad, stream())
    bad = [misc.CopyRegion(buf.data_ptr(), buf.data_ptr() + 512, 24)]  # bytes not a multiple of 16
    with pytest.raises(InvalidArgError):
        misc.copy_batch(bad, stream())
    misc.copy_batch([], stream())


def run_rows(fn, t, chunk):
    """fn(lo, n) over rows [0, t): one call, or calls on row chunks of `chunk` rows."""
    step = chunk or t
    for lo in range(0, t, step):
        fn(lo, min(step, t - lo))


@pytest.mark.parametrize("op", ["embedding", "embedding_rmsnorm", "rmsnorm", "add_rmsnorm", "shared_combine",
                                "shared_combine_add_rmsnorm", "mtp_prep"])
def test_dispatch_paths_bitwise(table, op):
    """One call over T >= LARGE_T rows (large-T layout) and the same rows in chunks of < 640 rows (small-T layout)
    give bitwise identical outputs and residuals."""
    t, chunk = 3001, 500
    x, r, routed, shared = bf(t, H, scale=3.0), bf(t, H, scale=8.0), bf(t, H), bf(t, H)
    w, wg = bf(H, scale=0.1), bf(H, scale=0.05)
    ids = torch.randint(0, V, (t,), device=DEV, dtype=torch.int32)
    s = stream()

    def run(chunked):
        out = torch.zeros(t, 2 * H, dtype=torch.bfloat16, device=DEV)  # ld 2H (mtp_prep fills both halves)
        res = r.clone()

        def call(lo, n):
            o, rs, xi, ii = ptr(out[lo:]), ptr(res[lo:]), ptr(x[lo:]), ptr(ids[lo:])
            if op == "embedding":
                misc.embedding(o, 2 * H, ptr(table), ii, n, H, s)
            elif op == "embedding_rmsnorm":
                misc.embedding_rmsnorm(o, 2 * H, rs, H, table=ptr(table), w=ptr(w), ids=ii, num_tokens=n, hidden=H,
                                       eps=EPS, stream=s)
            elif op == "rmsnorm":
                misc.rmsnorm(o, 2 * H, xi, H, ptr(w), n, H, EPS, s)
            elif op == "add_rmsnorm":
                misc.add_rmsnorm(o, 2 * H, rs, H, xi, H, ptr(w), n, H, EPS, s)
            elif op == "shared_combine":
                misc.shared_combine(o, 2 * H, ptr(routed[lo:]), H, ptr(shared[lo:]), H, xi, H, ptr(wg), n, H, s)
            elif op == "shared_combine_add_rmsnorm":
                misc.shared_combine_add_rmsnorm(o, 2 * H, rs, H, ptr(routed[lo:]), H, ptr(shared[lo:]), H, xi, H,
                                                ptr(wg), ptr(w), n, H, EPS, s)
            else:
                misc.mtp_prep(o, 2 * H, h=xi, ld_h=H, table=ptr(table), w_emb=ptr(w), w_hidden=ptr(wg), ids=ii,
                              h_rows=None, num_tokens=n, hidden=H, eps=EPS, stream=s)

        run_rows(call, t, chunk if chunked else None)
        torch.cuda.synchronize()
        return out, res

    (out_l, res_l), (out_s, res_s) = run(False), run(True)
    assert torch.equal(out_l, out_s) and torch.equal(res_l, res_s)
    assert bool(out_l[:, :H].ne(0).any())



def test_graph_capture():
    t = 640
    x, r, w = bf(t, H), bf(t, H), bf(H, scale=0.1)
    out, res = torch.empty_like(x), r.clone()
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            misc.add_rmsnorm(ptr(out), H, ptr(res), H, ptr(x), H, ptr(w), t, H, EPS, s.cuda_stream)
    res.copy_(r)
    g.replay()
    torch.cuda.synchronize()
    sref = x.float() + r.float()
    assert torch.equal(res, sref.to(torch.bfloat16))
    assert_bf16_close(out, gemma_norm_ref(sref, w))


def test_prefetch_l2():
    """L2 prefetch hint: any region sizes (0, a ragged tail, more than a chunk, 24 MB) eager and inside a captured
    graph; memory unchanged; invalid arguments rejected."""
    bufs = [torch.randint(0, 255, (n,), dtype=torch.uint8, device=DEV) for n in (0, 4100, 1 << 20, 24 << 20)]
    keep = [b.clone() for b in bufs]
    arr = [misc.PrefetchRegion(b.data_ptr(), b.numel()) for b in bufs]
    misc.prefetch_l2(arr, stream())
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            misc.prefetch_l2(arr, s.cuda_stream)
    g.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(bufs, keep))
    with pytest.raises(InvalidArgError):
        misc.prefetch_l2(arr + arr[:1], stream())
    bad = [misc.PrefetchRegion(bufs[2].data_ptr() + 8, 64)]
    with pytest.raises(InvalidArgError):
        misc.prefetch_l2(bad, stream())
    misc.prefetch_l2([], stream())


def test_preload_kernels():
    """Every kernel of the embedded cubins resolves (loads its module); idempotent; kernels still run after it."""
    n = preload_kernels()
    assert n > 100
    assert preload_kernels() == n
    x = torch.randn(3, H, device=DEV).to(torch.bfloat16)
    w = torch.randn(H, device=DEV).to(torch.bfloat16)
    y = torch.empty_like(x)
    misc.rmsnorm(ptr(y), H, ptr(x), H, ptr(w), 3, H, EPS, stream())
    torch.cuda.synchronize()
    assert torch.isfinite(y.float()).all()
