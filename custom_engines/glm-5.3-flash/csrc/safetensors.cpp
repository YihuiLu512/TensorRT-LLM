#include "safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <set>

#include "common.h"
#include "nlohmann/json.hpp"

namespace glm {

size_t dtype_size(DType t) {
  switch (t) {
    case DType::kBF16:
    case DType::kF16:
      return 2;
    case DType::kF32:
    case DType::kI32:
      return 4;
    case DType::kI64:
      return 8;
    case DType::kF8E4M3:
    case DType::kU8:
      return 1;
  }
  return 0;
}

DType dtype_from_str(const std::string& s) {
  if (s == "BF16") return DType::kBF16;
  if (s == "F32") return DType::kF32;
  if (s == "F16") return DType::kF16;
  if (s == "F8_E4M3") return DType::kF8E4M3;
  if (s == "I32") return DType::kI32;
  if (s == "I64") return DType::kI64;
  if (s == "U8") return DType::kU8;
  throw std::runtime_error("unsupported safetensors dtype " + s);
}

int64_t TensorInfo::numel() const {
  int64_t n = 1;
  for (auto d : shape) n *= d;
  return n;
}

int64_t TensorInfo::row_elems() const {
  int64_t n = 1;
  for (size_t i = 1; i < shape.size(); ++i) n *= shape[i];
  return n;
}

MappedFile::MappedFile(const std::string& path) {
  fd_ = open(path.c_str(), O_RDONLY);
  CHECK(fd_ >= 0, "cannot open " + path);
  struct stat st;
  CHECK(fstat(fd_, &st) == 0, "cannot stat " + path);
  size_ = st.st_size;
  void* p = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  CHECK(p != MAP_FAILED, "mmap failed " + path);
  data_ = static_cast<uint8_t*>(p);
}

MappedFile::~MappedFile() {
  if (data_) munmap(data_, size_);
  if (fd_ >= 0) close(fd_);
}

Checkpoint::Checkpoint(const std::string& dir) : dir_(dir) {
  std::set<std::string> files;
  std::ifstream idx(dir + "/model.safetensors.index.json");
  if (idx.good()) {
    auto j = nlohmann::json::parse(idx);
    for (auto& [k, v] : j["weight_map"].items()) files.insert(v.get<std::string>());
  } else {
    files.insert("model.safetensors");
  }
  for (const auto& f : files) {
    auto mf = std::make_unique<MappedFile>(dir + "/" + f);
    const uint8_t* base = mf->data();
    uint64_t hlen;
    memcpy(&hlen, base, 8);
    auto h = nlohmann::json::parse(std::string(reinterpret_cast<const char*>(base + 8), hlen));
    for (auto& [name, v] : h.items()) {
      if (name == "__metadata__") continue;
      TensorInfo ti;
      ti.file = f;
      ti.dtype = dtype_from_str(v["dtype"].get<std::string>());
      ti.shape = v["shape"].get<std::vector<int64_t>>();
      auto offs = v["data_offsets"].get<std::vector<size_t>>();
      ti.offset = 8 + hlen + offs[0];
      ti.nbytes = offs[1] - offs[0];
      tensors_[name] = std::move(ti);
    }
    files_[f] = std::move(mf);
  }
}

const TensorInfo& Checkpoint::info(const std::string& name) const {
  auto it = tensors_.find(name);
  CHECK(it != tensors_.end(), "missing checkpoint tensor " + name);
  return it->second;
}

const uint8_t* Checkpoint::data(const std::string& name) const {
  const auto& ti = info(name);
  return files_.at(ti.file)->data() + ti.offset;
}

std::vector<std::string> Checkpoint::names() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (auto& [k, v] : tensors_) out.push_back(k);
  return out;
}

}  // namespace glm
