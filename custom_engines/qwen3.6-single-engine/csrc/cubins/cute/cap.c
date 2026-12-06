// Capture of what the CuTe DSL generated launchers do (csrc/cubins/cute/capture.py links every export of a set with
// this file, libcuda_dialect_runtime_static.a and -Wl,--wrap=<the cudart calls below>): the kernel name, the
// load-time function attributes, and per launch the grid / block / dynamic smem / attribute list / parameter layout
// (cuKernelGetParamInfo) / parameter bytes. With CUTE_CAPTURE_LAUNCH=0 (default) nothing is launched: the generated
// host code only computes the parameters (it never reads device memory), so fake pointers are fine.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CAP_MAX_PARAMS 64
static char g_name[1024];
static int g_load_attrs[16][2], g_nload;
static FILE* g_out;
static const char* g_form;
static const char* g_case;

void cap_begin(FILE* out, const char* form, const char* case_json) {
  g_out = out;
  g_form = form;
  g_case = case_json;
  // cuKernelGetParamInfo needs a current context, and the generated loaders need not make one current (with a
  // sm_103a set, gemm_bf16 + gdn_fi only, every call failed with CUDA_ERROR_INVALID_CONTEXT): the runtime's primary.
  static int ctx;
  if (!ctx) cudaFree(0), ctx = 1;
}

cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t* cfg, const void* func, void** args);
cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* cfg, const void* func, void** args) {
  CUkernel k = (CUkernel)func;  // the cudaKernel_t of cudaLibraryGetKernel
  const char* nm = NULL;
  if (cuKernelGetName(&nm, k) != CUDA_SUCCESS || !nm) nm = "?";
  FILE* o = g_out ? g_out : stdout;
  fprintf(o, "{\"form\": \"%s\", \"case\": %s, \"kernel\": \"%s\", \"grid\": [%u, %u, %u], \"block\": [%u, %u, %u], "
             "\"smem\": %zu, \"attrs\": [",
          g_form ? g_form : "?", g_case ? g_case : "{}", nm, cfg->gridDim.x, cfg->gridDim.y, cfg->gridDim.z,
          cfg->blockDim.x, cfg->blockDim.y, cfg->blockDim.z, cfg->dynamicSmemBytes);
  for (unsigned i = 0; i < cfg->numAttrs; ++i) {
    const cudaLaunchAttribute* a = &cfg->attrs[i];
    int v[3] = {0, 0, 0};
    switch (a->id) {
      case cudaLaunchAttributeProgrammaticStreamSerialization: v[0] = a->val.programmaticStreamSerializationAllowed; break;
      case cudaLaunchAttributeClusterDimension:
        v[0] = (int)a->val.clusterDim.x, v[1] = (int)a->val.clusterDim.y, v[2] = (int)a->val.clusterDim.z;
        break;
      case cudaLaunchAttributeCooperative: v[0] = a->val.cooperative; break;
      default: v[0] = -1; break;  // unknown to the Rust launcher: the check fails on it
    }
    fprintf(o, "%s[%d, %d, %d, %d]", i ? ", " : "", (int)a->id, v[0], v[1], v[2]);
  }
  fprintf(o, "], \"load_attrs\": [");
  for (int i = 0; i < g_nload; ++i) fprintf(o, "%s[%d, %d]", i ? ", " : "", g_load_attrs[i][0], g_load_attrs[i][1]);
  fprintf(o, "], \"params\": [");
  size_t off, sz, n = 0;
  size_t offs[CAP_MAX_PARAMS], szs[CAP_MAX_PARAMS], total = 0;
  for (; n < CAP_MAX_PARAMS && cuKernelGetParamInfo(k, n, &off, &sz) == CUDA_SUCCESS; ++n) {
    offs[n] = off, szs[n] = sz;
    if (off + sz > total) total = off + sz;
    fprintf(o, "%s[%zu, %zu]", n ? ", " : "", off, sz);
  }
  unsigned char* buf = (unsigned char*)calloc(total ? total : 1, 1);
  for (size_t i = 0; i < n; ++i) memcpy(buf + offs[i], args[i], szs[i]);
  fprintf(o, "], \"bytes\": \"");
  for (size_t i = 0; i < total; ++i) fprintf(o, "%02x", buf[i]);
  fprintf(o, "\"}\n");
  free(buf);
  const char* e = getenv("CUTE_CAPTURE_LAUNCH");
  if (e && !strcmp(e, "1")) return __real_cudaLaunchKernelExC(cfg, func, args);
  return cudaSuccess;
}

cudaError_t __real_cudaLibraryGetKernel(cudaKernel_t* k, cudaLibrary_t lib, const char* name);
cudaError_t __wrap_cudaLibraryGetKernel(cudaKernel_t* k, cudaLibrary_t lib, const char* name) {
  snprintf(g_name, sizeof(g_name), "%s", name);
  g_nload = 0;
  return __real_cudaLibraryGetKernel(k, lib, name);
}

static void add_load(int attr, int v) {
  if (g_nload < 16) g_load_attrs[g_nload][0] = attr, g_load_attrs[g_nload][1] = v, ++g_nload;
}

cudaError_t __real_cudaFuncSetAttribute(const void* f, enum cudaFuncAttribute a, int v);
cudaError_t __wrap_cudaFuncSetAttribute(const void* f, enum cudaFuncAttribute a, int v) {
  add_load((int)a, v);
  return __real_cudaFuncSetAttribute(f, a, v);
}

cudaError_t __real_cudaKernelSetAttributeForDevice(cudaKernel_t k, enum cudaFuncAttribute a, int v, int dev);
cudaError_t __wrap_cudaKernelSetAttributeForDevice(cudaKernel_t k, enum cudaFuncAttribute a, int v, int dev) {
  if (dev == 0) add_load((int)a, v);
  return __real_cudaKernelSetAttributeForDevice(k, a, v, dev);
}
