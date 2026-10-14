#include "src/common/util/random.hpp"

#include <limits>
#include <random>
#include <stdexcept>

namespace caracal::common::util {

std::vector<std::float32_t> UniformTable(std::size_t dims, std::size_t num_vecs,
                                         std::uint64_t seed) {
  if (dims == 0 || num_vecs == 0) {
    throw std::invalid_argument("UniformTable: dims and num_vecs must be > 0");
  }
  if (num_vecs > std::numeric_limits<std::size_t>::max() / dims) {
    throw std::length_error("UniformTable: dims * num_vecs overflows size_t");
  }

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> uniform(0.0F, 1.0F);

  std::vector<std::float32_t> table(dims * num_vecs);
  for (auto& value : table) {
    value = static_cast<std::float32_t>(uniform(rng));
  }
  return table;
}

}  // namespace caracal::common::util
