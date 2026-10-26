#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "src/common/pir/buckets.hpp"

namespace caracal::client::pir {

inline constexpr std::uint32_t kNoLabel =
    std::numeric_limits<std::uint32_t>::max();

[[nodiscard]] std::vector<std::uint32_t> PlaceLabels(
    const common::pir::BucketLayout& layout,
    std::span<const std::uint32_t> labels);

}  // namespace caracal::client::pir
