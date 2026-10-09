// SPDX-License-Identifier: Apache-2.0
#include "src/data/vector_generator.hpp"

#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace caracal::data {

VectorGenerator::VectorGenerator(std::size_t dims, std::size_t num_vecs,
                                 std::uint64_t seed)
    : dims_(dims), num_vecs_(num_vecs) {
  if (dims == 0 || num_vecs == 0) {
    throw std::invalid_argument(
        "VectorGenerator: dims and num_vecs must be > 0");
  }
  if (num_vecs > std::numeric_limits<std::size_t>::max() / dims) {
    throw std::length_error(
        "VectorGenerator: dims * num_vecs overflows size_t");
  }

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> uniform(0.0F, 1.0F);

  table_.resize(dims * num_vecs);
  for (auto& value : table_) {
    value = static_cast<std::float32_t>(uniform(rng));
  }
}

std::vector<std::float32_t> VectorGenerator::release() && {
  num_vecs_ = 0;
  return std::move(table_);
}

}  // namespace caracal::data
