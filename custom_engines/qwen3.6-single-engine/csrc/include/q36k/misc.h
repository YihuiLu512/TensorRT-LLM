#pragma once
// Types and limits of the misc kernels (csrc/misc/misc.cu, launched by crates/q36k/src/misc.rs and misc/norm.rs,
// which document the operations and their numerics).
#include <stdint.h>

// One gather of a batched row gather: out[i, :cols] = in[idx[i], :cols] (bf16, row strides in elements).
typedef struct {
  void* out;
  int64_t ld_out;
  const void* in;
  int64_t ld_in;
  int64_t cols;
} q36k_gather;
#define Q36K_GATHER_BATCH_MAX 4

// One region of a batched device-to-device copy (16-B aligned, bytes a multiple of 16).
typedef struct {
  void* dst;
  const void* src;
  int64_t bytes;
} q36k_copy;
#define Q36K_COPY_BATCH_MAX 256

// One region of a batched L2 prefetch.
typedef struct {
  const void* p;
  int64_t bytes;
} q36k_prefetch_region;
#define Q36K_PREFETCH_MAX 4
