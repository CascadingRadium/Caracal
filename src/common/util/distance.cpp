#include "src/common/util/distance.hpp"

#include <cstddef>
#include <stdexcept>

namespace caracal::common::util {

std::float32_t L2Squared(std::span<const std::float32_t> a,
                         std::span<const std::float32_t> b) {
  if (a.size() != b.size()) {
    throw std::invalid_argument("L2Squared: vectors differ in length");
  }
  std::float32_t sum = 0.0F32;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const std::float32_t diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
}

}  // namespace caracal::common::util
