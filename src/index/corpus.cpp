#include "src/index/corpus.hpp"

#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "src/io/write_io.hpp"

namespace caracal::index {

Corpus::Corpus(io::ReadIO file, std::size_t dims, std::size_t offset)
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
  const std::size_t row_bytes = dims * sizeof(std::float32_t);
  const std::size_t payload = bytes.size() - offset;
  if (payload == 0 || payload % row_bytes != 0) {
    throw std::invalid_argument(
        "Corpus: values must be a non-zero multiple of dims");
  }
  values_ = {reinterpret_cast<const std::float32_t*>(bytes.data() + offset),
             payload / sizeof(std::float32_t)};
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
    io::WriteIO out(path);
    out.Write({reinterpret_cast<const std::uint8_t*>(values.data()),
               values.size_bytes()});
    out.Close();
  }
  std::error_code ignored;
  try {
    io::ReadIO file(path, io::ReadMode::kMap);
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
  return values_.subspan(std::size_t{id} * dims_, dims_);
}

}  // namespace caracal::index
