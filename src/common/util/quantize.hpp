#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

namespace caracal::common::util {

inline constexpr std::uint32_t kQuantMax = 255;

[[nodiscard]] std::uint32_t Quantize8(std::float32_t x);

[[nodiscard]] std::vector<std::uint32_t> Quantize8(
    std::span<const std::float32_t> values);

[[nodiscard]] std::uint64_t SquaredNorm(std::span<const std::uint32_t> v);

[[nodiscard]] constexpr std::uint64_t MaxQuantizedDistance(std::size_t dims) {
  return std::uint64_t{dims} * kQuantMax * kQuantMax;
}

}  // namespace caracal::common::util
