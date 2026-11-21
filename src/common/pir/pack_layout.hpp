#pragma once

#include <cstddef>
#include <cstdint>

#include "src/common/pir/pir_params.hpp"

namespace caracal::common::pir {

inline constexpr std::size_t kIdBytes = 3;
inline constexpr std::size_t kNormBytes = 4;
inline constexpr std::uint32_t kPaddingId =
    (std::uint32_t{1} << (8 * kIdBytes)) - 1;
inline constexpr std::uint64_t kNormLimit = std::uint64_t{1}
                                            << (8 * kNormBytes);

inline constexpr std::size_t kMaxDims = kPirPolyDegree - kIdBytes - kNormBytes;

inline constexpr std::size_t kPadBits = 2;
inline constexpr std::uint32_t kPadPattern = 1;
inline constexpr std::size_t kUnpaddedBits = kPirPlainBits - kPadBits;

[[nodiscard]] std::size_t PackedPointValues(std::size_t dims);
[[nodiscard]] std::size_t PointsPerPlaintext(std::size_t dims);
[[nodiscard]] std::uint32_t PadValue(std::uint32_t byte);

}  // namespace caracal::common::pir
