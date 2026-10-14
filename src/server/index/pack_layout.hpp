#pragma once

#include <cstddef>

#include "src/common/pir/pir_params.hpp"

// How Snapshot::pack_lists lays out one point for PIR, one value per PIR
// plaintext coefficient: its d 8-bit coordinates, then its ID and its squared
// norm as big-endian bytes. The index build uses it to size lists so that
// each one fills a single plaintext.
namespace caracal::server::index {

inline constexpr std::size_t kIdBytes = 3;
inline constexpr std::size_t kNormBytes = 3;

// Values one point of `dims` dimensions takes: dims + kIdBytes + kNormBytes.
[[nodiscard]] constexpr std::size_t PackedPointValues(std::size_t dims) {
  return dims + kIdBytes + kNormBytes;
}

// Points of `dims` dimensions that fit in one PIR plaintext,
// floor(N / PackedPointValues(dims)) with N = common::pir::kPirPolyDegree,
// at least 1 (SIFT, d = 128: 30; Deep1B, d = 96: 40).
[[nodiscard]] constexpr std::size_t PointsPerPlaintext(std::size_t dims) {
  const std::size_t m = common::pir::kPirPolyDegree / PackedPointValues(dims);
  return m > 0 ? m : 1;
}

}  // namespace caracal::server::index
