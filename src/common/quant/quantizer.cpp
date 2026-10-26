#include "src/common/quant/quantizer.hpp"

#include "src/common/quant/scalar_quantizer.hpp"

namespace caracal::common::quant {

std::uint64_t SquaredNorm(std::span<const std::uint32_t> codes) {
  std::uint64_t sum = 0;
  for (const std::uint32_t x : codes) {
    sum += std::uint64_t{x} * x;
  }
  return sum;
}

std::unique_ptr<const Quantizer> MakeQuantizer() {
  return std::make_unique<const ScalarQuantizer>();
}

}  // namespace caracal::common::quant
