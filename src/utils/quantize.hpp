// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

// 8-bit quantization for the HE boundary. Homomorphic arithmetic works on
// integers mod t, so float vectors are mapped to [0, 255] first, the same
// precision Panther's datasets use. Caracal's POC vectors lie in [0, 1).
namespace caracal::utils {

inline constexpr std::uint32_t kQuantMax = 255;

// round(x * 255), clamped to [0, 255].
[[nodiscard]] inline std::uint32_t Quantize8(std::float32_t x) {
  const float scaled = std::round(static_cast<float>(x) * kQuantMax);
  return static_cast<std::uint32_t>(std::clamp(scaled, 0.0F, float{kQuantMax}));
}

[[nodiscard]] inline std::vector<std::uint32_t> Quantize8(
    std::span<const std::float32_t> values) {
  std::vector<std::uint32_t> out(values.size());
  std::ranges::transform(values, out.begin(),
                         [](std::float32_t x) { return Quantize8(x); });
  return out;
}

[[nodiscard]] inline std::uint64_t SquaredNorm(
    std::span<const std::uint32_t> v) {
  std::uint64_t sum = 0;
  for (const std::uint32_t x : v) {
    sum += std::uint64_t{x} * x;
  }
  return sum;
}

// Largest possible squared distance between two quantized vectors of
// `dims` dimensions; must stay below t so distances never wrap mod t.
[[nodiscard]] constexpr std::uint64_t MaxQuantizedDistance(std::size_t dims) {
  return std::uint64_t{dims} * kQuantMax * kQuantMax;
}

}  // namespace caracal::utils
