#include "src/server/index/corpus.hpp"

#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace caracal::server::index {

Corpus::Corpus(common::io::ReadIO file, std::size_t dims, RowLayout layout)
    : dims_(dims), num_ids_(layout.num_rows), layout_(layout) {
  if (dims == 0) {
    throw std::invalid_argument("Corpus: dims must be > 0");
  }
  if (layout.num_rows == 0) {
    throw std::invalid_argument("Corpus: no rows");
  }
  if (layout.num_rows > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("Corpus: too many rows for std::uint32_t IDs");
  }
  if (layout.stride < dims || layout.offset > layout.stride - dims) {
    throw std::invalid_argument("Corpus: a row's values must fit its stride");
  }
  const auto bytes = file.bytes();
  const std::size_t words = bytes.size() / sizeof(std::float32_t);
  if (layout.num_rows > words / layout.stride) {
    throw std::invalid_argument("Corpus: file is shorter than its rows");
  }
  values_ = reinterpret_cast<const std::float32_t*>(bytes.data());
  files_.push_back(std::move(file));
  live_.resize(layout.num_rows);
  std::iota(live_.begin(), live_.end(), std::uint32_t{0});
}

Corpus::Corpus(std::vector<common::io::ReadIO> files, std::size_t dims,
               std::vector<const std::float32_t*> rows)
    : files_(std::move(files)),
      dims_(dims),
      num_ids_(rows.size()),
      rows_(std::move(rows)) {
  if (dims == 0) {
    throw std::invalid_argument("Corpus: dims must be > 0");
  }
  if (rows_.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("Corpus: too many rows for std::uint32_t IDs");
  }
  for (std::size_t id = 0; id < rows_.size(); ++id) {
    if (rows_[id] != nullptr) {
      live_.push_back(static_cast<std::uint32_t>(id));
    }
  }
  if (live_.empty()) {
    throw std::invalid_argument("Corpus: no rows");
  }
}

std::span<const std::float32_t> Corpus::vector(std::uint32_t id) const {
  if (id >= size()) {
    throw std::out_of_range("Corpus::vector: ID out of range");
  }
  if (!rows_.empty()) {
    if (rows_[id] == nullptr) {
      throw std::out_of_range("Corpus::vector: ID was deleted");
    }
    return {rows_[id], dims_};
  }
  return {values_ + std::size_t{id} * layout_.stride + layout_.offset, dims_};
}

}  // namespace caracal::server::index
