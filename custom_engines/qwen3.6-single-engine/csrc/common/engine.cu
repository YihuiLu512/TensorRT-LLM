// Engine glue kernels for device-side MTP step metadata (launched by crates/q36k/src/engine.rs, which documents
// their semantics). All kernels launch with PDL (pdl.cuh); none has a prologue to overlap.
#include "pdl.cuh"
#include "ptx.cuh"

namespace {

[[maybe_unused]]
__global__ void mtp_meta_kernel(int32_t* ids, int32_t* last_rows, int32_t* step_pos, int32_t* step_kv, int64_t ld_step,
                                int64_t num_steps, const int32_t* out_tokens, int64_t ld_out, const int32_t* num_out,
                                const int32_t* pos0, int64_t nd, int64_t q, const int32_t* pl_rows,
                                const int32_t* out_p, int64_t npl, const int32_t* kv_off, int32_t* step_kv_win) {
  q36k::pdl_wait_trigger();
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i < nd) {
    const int64_t b = i;
    const int n = max(num_out[b], 1);
    const int32_t* o = out_tokens + b * ld_out;
    for (int64_t j = 0; j < q; ++j) ids[b * q + j] = o[j < n ? j : n - 1];
    last_rows[b] = static_cast<int32_t>(b * q + n - 1);
    for (int64_t s = 0; s < num_steps; ++s) {
      const int32_t p = pos0[b] + n - 1 + static_cast<int32_t>(s + 1);
      step_pos[s * ld_step + b] = p;
      step_kv[s * ld_step + b] = p + 1;
      if (step_kv_win) step_kv_win[s * ld_step + b] = p + 1 - kv_off[b];
    }
  } else if (i < nd + npl) {
    const int64_t r = i - nd;
    ids[pl_rows[r]] = out_p[r];
    if (step_kv_win) {
      for (int64_t s = 0; s < num_steps; ++s) step_kv_win[s * ld_step + i] = step_kv[s * ld_step + i] - kv_off[i];
    }
  }
}

[[maybe_unused]]
__global__ void fill_drafts_kernel(int32_t* ids, int64_t nd, int64_t q, const int32_t* slots,
                                   const int32_t* slot_drafts, int64_t ld) {
  q36k::pdl_wait_trigger();
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  const int64_t k = q - 1;
  if (i >= nd * k) return;
  const int64_t b = i / k, j = i % k;
  ids[b * q + 1 + j] = slot_drafts[slots[b] * ld + j];
}

[[maybe_unused]]
__global__ void store_drafts_kernel(int32_t* slot_drafts, int64_t ld, int64_t k, const int32_t* drafts, int64_t n,
                                    const int32_t* slots) {
  q36k::pdl_wait_trigger();
  const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= n * k) return;
  const int64_t b = i % n, j = i / n;
  slot_drafts[slots[b] * ld + j] = drafts[j * n + b];
}

}  // namespace
