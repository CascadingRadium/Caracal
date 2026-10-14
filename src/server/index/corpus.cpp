#include "src/server/index/corpus.hpp"

#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "src/common/io/write_io.hpp"

namespace caracal::server::index {

Corpus::Corpus(common::io::ReadIO file, std::size_t dims, std::size_t offset,
               std::span<const std::uint32_t> ids)
    : file_(std::move(file)), dims_(dims), offset_(offset) {
  if (!file_.mapped()) {
    throw std::invalid_argument("Corpus: file must be memory-mapped");
  }
  if (dims == 0) {
    throw std::invalid_argument("Corpus: dims must be > 0");
  }
  const auto bytes = file_.bytes();
  if (offset > bytes.size() || offset % alignof(std::float32_t) != 0) {
    throw std::invalid_argument("Corpus: bad vector offset");
  }
  const std::size_t vector_bytes = dims * sizeof(std::float32_t);
  const std::size_t payload = bytes.size() - offset;
  if (payload == 0 || payload % vector_bytes != 0) {
    throw std::invalid_argument(
        "Corpus: values must be a non-zero multiple of dims");
  }
  values_ = {reinterpret_cast<const std::float32_t*>(bytes.data() + offset),
             payload / sizeof(std::float32_t)};

  const std::size_t n = size();
  id_to_index_.resize(n);
  if (ids.empty()) {
    std::iota(id_to_index_.begin(), id_to_index_.end(), std::uint32_t{0});
    return;
  }
  if (ids.size() != n) {
    throw std::invalid_argument("Corpus: need one ID per vector");
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (ids[i] >= n) {
      throw std::invalid_argument("Corpus: ID out of range");
    }
    id_to_index_[ids[i]] = static_cast<std::uint32_t>(i);
  }
}

Corpus Corpus::CreateTemp(std::size_t dims,
                          std::span<const std::float32_t> values) {
  if (dims == 0 || values.empty() || values.size() % dims != 0) {
    throw std::invalid_argument(
        "Corpus: values must be a non-zero multiple of dims");
  }
  static std::atomic<std::uint64_t> counter{0};
  const auto path = std::filesystem::temp_directory_path() /
                    ("caracal_corpus_" + std::to_string(::getpid()) + "_" +
                     std::to_string(counter.fetch_add(1)) + ".bin");
  {
    common::io::WriteIO out(path);
    out.Write({reinterpret_cast<const std::uint8_t*>(values.data()),
               values.size_bytes()});
    out.Close();
  }
  std::error_code ignored;
  try {
    common::io::ReadIO file(path, common::io::ReadMode::kMap);
    std::filesystem::remove(path, ignored);  // the mapping and fd stay valid
    return Corpus(std::move(file), dims);
  } catch (...) {
    std::filesystem::remove(path, ignored);
    throw;
  }
}

std::span<const std::float32_t> Corpus::vector(std::uint32_t id) const {
  if (id >= size()) {
    throw std::out_of_range("Corpus::vector: ID out of range");
  }
  return values_.subspan(std::size_t{id_to_index_[id]} * dims_, dims_);
}

}  // namespace caracal::server::index
