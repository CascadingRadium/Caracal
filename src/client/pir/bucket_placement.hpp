#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "src/common/pir/buckets.hpp"

namespace caracal::client::pir {

inline constexpr std::uint32_t kNoLabel =
    std::numeric_limits<std::uint32_t>::max();

// One label (or kNoLabel) per bucket. `labels` come nearest first, as
// SelectClusters reveals them. Keeps each label, nearest first, while the kept
// ones still get distinct buckets, and drops the rest; the nearest label is
// always kept. The server still gets one query per bucket, so it cannot tell
// how many were dropped.
[[nodiscard]] std::vector<std::uint32_t> PlaceLabels(
    const common::pir::BucketLayout& layout,
    std::span<const std::uint32_t> labels);

}  // namespace caracal::client::pir
