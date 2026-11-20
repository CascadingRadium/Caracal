#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/common/pir/cuckoo_layout.hpp"

namespace caracal::client::pir {

inline constexpr std::uint32_t kNoLabel =
    std::numeric_limits<std::uint32_t>::max();

[[nodiscard]] std::vector<std::uint32_t> PlaceLabels(
    const common::pir::BucketLayout& layout,
    std::span<const std::uint32_t> ranked);

[[nodiscard]] std::vector<std::uint32_t> PlaceLabels(
    const common::pir::CuckooLayout& layout,
    std::span<const std::uint32_t> labels);

[[nodiscard]] std::size_t CellOf(const common::pir::BucketLayout& layout,
                                 std::size_t bucket, std::uint32_t label);

[[nodiscard]] std::size_t CellOf(const common::pir::CuckooLayout& layout,
                                 std::size_t bucket, std::uint32_t label);

}  // namespace caracal::client::pir
