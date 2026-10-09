#include "src/index/corpus.hpp"

#include <stdexcept>

namespace caracal::index {

Corpus::Corpus(std::size_t dims, std::span<const std::float32_t> values)
    : dims_(dims), values_(values) {
  if (dims == 0) {
    throw std::invalid_argument("Corpus: dims must be > 0");
  }
  if (values_.empty() || values_.size() % dims != 0) {
    throw std::invalid_argument(
        "Corpus: values must be a non-zero multiple of dims");
  }
}

std::span<const std::float32_t> Corpus::vector(std::uint32_t id) const {
  if (id >= size()) {
    throw std::out_of_range("Corpus::vector: ID out of range");
  }
  return values_.subspan(std::size_t{id} * dims_, dims_);
}

}  // namespace caracal::index
