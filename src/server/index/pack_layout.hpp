#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/common/pir/pir_params.hpp"

namespace caracal::server::index {

inline constexpr std::size_t kIdBytes = 3;
inline constexpr std::size_t kNormBytes = 3;
inline constexpr std::uint32_t kPaddingId =
    (std::uint32_t{1} << (8 * kIdBytes)) - 1;
inline constexpr std::uint64_t kNormLimit = std::uint64_t{1}
                                            << (8 * kNormBytes);

inline constexpr std::size_t kMaxDims =
    common::pir::kPirPolyDegree - kIdBytes - kNormBytes;

[[nodiscard]] constexpr std::size_t PackedPointValues(std::size_t dims) {
  return dims + kIdBytes + kNormBytes;
}
[[nodiscard]] constexpr std::size_t PointsPerPlaintext(std::size_t dims) {
  if (dims == 0 || dims > kMaxDims) {
    throw std::invalid_argument(
        "pack_layout: dims must be in [1, 4090] (kMaxDims); a point must fit "
        "in one PIR plaintext");
  }
  return common::pir::kPirPolyDegree / PackedPointValues(dims);
}

}  // namespace caracal::server::index
