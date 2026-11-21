#include "src/server/index/corpus.hpp"

#include <stdexcept>
#include <utility>

namespace caracal::server::index {

Corpus::Corpus(common::io::ReadIO file, std::size_t dims, RowLayout layout)
    : file_(std::move(file)), dims_(dims), layout_(layout) {
  if (dims == 0) {
    throw std::invalid_argument("Corpus: dims must be > 0");
  }
  if (layout.num_rows == 0) {
    throw std::invalid_argument("Corpus: no rows");
  }
  if (layout.stride < dims || layout.offset > layout.stride - dims) {
    throw std::invalid_argument("Corpus: a row's values must fit its stride");
  }
  const auto bytes = file_.bytes();
  const std::size_t words = bytes.size() / sizeof(std::float32_t);
  if (layout.num_rows > words / layout.stride) {
    throw std::invalid_argument("Corpus: file is shorter than its rows");
  }
  values_ = reinterpret_cast<const std::float32_t*>(bytes.data());
}

std::span<const std::float32_t> Corpus::vector(std::uint32_t id) const {
  if (id >= size()) {
    throw std::out_of_range("Corpus::vector: ID out of range");
  }
  return {values_ + std::size_t{id} * layout_.stride + layout_.offset, dims_};
}

}  // namespace caracal::server::index
