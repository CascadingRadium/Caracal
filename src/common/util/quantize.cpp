#include "src/common/util/quantize.hpp"

#include <algorithm>
#include <cmath>

namespace caracal::common::util {

std::uint32_t Quantize8(std::float32_t x) {
  if (std::isnan(x)) {
    return 0;
  }
  const float scaled = std::round(static_cast<float>(x) * kQuantMax);
  return static_cast<std::uint32_t>(std::clamp(scaled, 0.0F, float{kQuantMax}));
}

std::vector<std::uint32_t> Quantize8(std::span<const std::float32_t> values) {
  std::vector<std::uint32_t> out(values.size());
  std::ranges::transform(values, out.begin(),
                         [](std::float32_t x) { return Quantize8(x); });
  return out;
}

std::uint64_t SquaredNorm(std::span<const std::uint32_t> v) {
  std::uint64_t sum = 0;
  for (const std::uint32_t x : v) {
    sum += std::uint64_t{x} * x;
  }
  return sum;
}

}  // namespace caracal::common::util
