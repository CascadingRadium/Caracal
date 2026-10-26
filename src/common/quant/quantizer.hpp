#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdfloat>
#include <vector>

namespace caracal::common::quant {

inline constexpr std::uint32_t kCodeMax = 255;

[[nodiscard]] constexpr std::uint64_t MaxQuantizedDistance(std::size_t dims) {
  return std::uint64_t{dims} * kCodeMax * kCodeMax;
}

[[nodiscard]] std::uint64_t SquaredNorm(std::span<const std::uint32_t> codes);

class Quantizer {
 public:
  Quantizer() = default;
  Quantizer(const Quantizer&) = delete;
  Quantizer& operator=(const Quantizer&) = delete;
  Quantizer(Quantizer&&) = delete;
  Quantizer& operator=(Quantizer&&) = delete;
  virtual ~Quantizer() = default;

  [[nodiscard]] virtual std::vector<std::uint32_t> Quantize(
      std::span<const std::float32_t> values) const = 0;
};

[[nodiscard]] std::unique_ptr<const Quantizer> MakeQuantizer();

}  // namespace caracal::common::quant
