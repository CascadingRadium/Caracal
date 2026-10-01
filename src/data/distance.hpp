// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <span>
#include <stdexcept>
#include <stdfloat>

namespace caracal::data {

// Squared Euclidean distance between two vectors of equal length. Throws
// std::invalid_argument if the lengths differ.
[[nodiscard]] inline std::float32_t L2Squared(
    std::span<const std::float32_t> a, std::span<const std::float32_t> b) {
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

}  // namespace caracal::data
