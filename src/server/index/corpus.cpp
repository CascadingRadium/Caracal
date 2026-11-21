#include "src/server/index/corpus.hpp"

#include <stdexcept>
#include <utility>

namespace caracal::server::index {

Corpus::Corpus(common::io::ReadIO file, std::size_t dims)
    : file_(std::move(file)), dims_(dims) {
  if (file_.size() == 0) {
    throw std::invalid_argument("Corpus: file is empty");
  }
  if (dims == 0) {
    throw std::invalid_argument("Corpus: dims must be > 0");
  }
  const auto bytes = file_.bytes();
  if (bytes.size() % (dims * sizeof(std::float32_t)) != 0) {
    throw std::invalid_argument(
        "Corpus: values must be a non-zero multiple of dims");
  }
  values_ = {reinterpret_cast<const std::float32_t*>(bytes.data()),
             bytes.size() / sizeof(std::float32_t)};
}

std::span<const std::float32_t> Corpus::vector(std::uint32_t id) const {
  if (id >= size()) {
    throw std::out_of_range("Corpus::vector: ID out of range");
  }
  return values_.subspan(std::size_t{id} * dims_, dims_);
}

}  // namespace caracal::server::index
