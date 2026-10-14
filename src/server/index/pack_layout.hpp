#pragma once

#include <cstddef>
#include <cstdint>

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

[[nodiscard]] std::size_t PackedPointValues(std::size_t dims);
[[nodiscard]] std::size_t PointsPerPlaintext(std::size_t dims);

}  // namespace caracal::server::index
