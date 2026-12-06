// Memory-mapped reader for sharded safetensors checkpoints.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace glm {

enum class DType { kBF16, kF32, kF8E4M3, kF16, kI32, kI64, kU8 };

size_t dtype_size(DType t);
DType dtype_from_str(const std::string& s);

struct TensorInfo {
  std::string file;
  DType dtype;
  std::vector<int64_t> shape;
  size_t offset = 0;  // absolute byte offset in file
  size_t nbytes = 0;
  int64_t numel() const;
  int64_t dim0() const { return shape.empty() ? 1 : shape[0]; }
  // Elements per dim-0 row (product of the trailing dims).
  int64_t row_elems() const;
};

class MappedFile {
 public:
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  int fd_ = -1;
  uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

class Checkpoint {
 public:
  explicit Checkpoint(const std::string& dir);
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  const uint8_t* data(const std::string& name) const;
  const std::string& dir() const { return dir_; }
  std::vector<std::string> names() const;

 private:
  std::string dir_;
  std::unordered_map<std::string, TensorInfo> tensors_;
  std::unordered_map<std::string, std::unique_ptr<MappedFile>> files_;
};

}  // namespace glm
