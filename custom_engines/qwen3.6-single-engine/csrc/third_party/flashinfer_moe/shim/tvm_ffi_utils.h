#pragma once
// q36k shim for FlashInfer's tvm_ffi_utils.h: the vendored trtllm-gen routing sources only use the
// TVM_FFI_ICHECK* / TVM_FFI_LOG_AND_THROW stream-style checks. They throw flashinfer::Error, which
// the q36k C entry points catch and map to a status code. No TVM FFI dependency.
#include <sstream>
#include <string>

#include "flashinfer/exception.h"

namespace q36k_tvm_shim {
class CheckFailure {
 public:
  CheckFailure(const char* file, int line, const char* what) : file_(file), line_(line) {
    oss_ << what;
  }
  template <typename T>
  CheckFailure& operator<<(T&& v) {
    oss_ << std::forward<T>(v);
    return *this;
  }
  ~CheckFailure() noexcept(false) {
    throw flashinfer::Error("check", file_, line_, oss_.str());
  }

 private:
  const char* file_;
  int line_;
  std::ostringstream oss_;
};
}  // namespace q36k_tvm_shim

#define TVM_FFI_ICHECK(cond) \
  if (cond) {                \
  } else                     \
    q36k_tvm_shim::CheckFailure(__FILE__, __LINE__, "Check failed: " #cond " ")
#define TVM_FFI_ICHECK_LE(a, b) TVM_FFI_ICHECK((a) <= (b))
#define TVM_FFI_LOG_AND_THROW(kind) q36k_tvm_shim::CheckFailure(__FILE__, __LINE__, #kind ": ")
