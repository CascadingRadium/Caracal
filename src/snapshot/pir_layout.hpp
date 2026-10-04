// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/data/cluster.hpp"
#include "src/ivf/ivf_index.hpp"

// How an inverted list becomes one PIR element (Panther's PirData,
// OpenPanther experimental/panther/protocol/common.cc). Every value is one
// byte stored in one PIR coefficient (< 2^12, leaving headroom bits).
//
// A list is padded to `points_per_list` points, the longest list's length,
// so every element has the same size and the reply does not reveal list
// sizes. Point i of a list occupies values [i * point_values(), ...):
//   - dims coordinates, 8-bit quantized (utils::Quantize8);
//   - its vector ID, 3 bytes, most significant first;
//   - its squared norm ||p||^2 of the quantized coordinates, 3 bytes, most
//     significant first (step 6 needs it: ||q - p||^2 = ||q||^2 - 2<q, p> +
//     ||p||^2).
// A padding point has zero coordinates, ID kPirPaddingId and the largest
// possible squared distance as its norm, so it never beats a real point.
namespace caracal::snapshot {

inline constexpr std::size_t kPirIdBytes = 3;
inline constexpr std::size_t kPirNormBytes = 3;
inline constexpr std::uint32_t kPirPaddingId = 0xFFFFFF;

// Public shape of every element. Known to both sides.
struct PirLayout {
  std::size_t dims = 0;
  std::size_t points_per_list = 0;

  [[nodiscard]] std::size_t point_values() const noexcept {
    return dims + kPirIdBytes + kPirNormBytes;
  }
  [[nodiscard]] std::size_t element_values() const noexcept {
    return points_per_list * point_values();
  }
};

// One point decoded from an element.
struct PirPoint {
  std::vector<std::uint32_t> coords;  // quantized, each < 256
  std::uint32_t id = 0;               // kPirPaddingId for padding
  std::uint32_t norm = 0;
};

// The layout for `index`. Throws std::invalid_argument if a vector ID or a
// squared norm would not fit in 3 bytes (num_vectors >= kPirPaddingId, or
// dims * 255^2 >= 2^24).
[[nodiscard]] PirLayout MakePirLayout(const ivf::IvfIndex& index);

// List `list_id` of `index` as one element (layout.element_values()
// values). Throws std::out_of_range if list_id >= num_lists().
[[nodiscard]] std::vector<std::uint32_t> PackList(const ivf::IvfIndex& index,
                                                  const PirLayout& layout,
                                                  std::size_t list_id);

// Every list of `index` as one element each, in real list ID order:
// num_lists() x layout.element_values() values, row-major.
[[nodiscard]] std::vector<std::uint32_t> PackLists(const ivf::IvfIndex& index,
                                                   const PirLayout& layout);

// Point `point` of `element` (element_values() values, each < 256). Throws
// std::invalid_argument if the element has the wrong size or a value does
// not fit in a byte, std::out_of_range if point >= points_per_list.
[[nodiscard]] PirPoint UnpackPoint(const PirLayout& layout,
                                   std::span<const std::uint32_t> element,
                                   std::size_t point);

}  // namespace caracal::snapshot
