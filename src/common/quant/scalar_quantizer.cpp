#include "src/common/quant/scalar_quantizer.hpp"

#include <algorithm>
#include <cmath>

namespace caracal::common::quant {

namespace {

std::uint32_t QuantizeOne(std::float32_t x) {
  if (std::isnan(x)) {
    return 0;
  }
  const float scaled = std::round(static_cast<float>(x) * kCodeMax);
  return static_cast<std::uint32_t>(std::clamp(scaled, 0.0F, float{kCodeMax}));
}

}  // namespace

std::vector<std::uint32_t> ScalarQuantizer::Quantize(
    std::span<const std::float32_t> values) const {
  std::vector<std::uint32_t> out(values.size());
  std::ranges::transform(values, out.begin(), QuantizeOne);
  return out;
}

}  // namespace caracal::common::quant
