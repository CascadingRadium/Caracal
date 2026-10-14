#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "src/common/pir/buckets.hpp"

namespace caracal::client {

// Marks a bucket that holds none of the selected labels: it is asked for its
// padding cell.
inline constexpr std::uint32_t kNoLabel =
    std::numeric_limits<std::uint32_t>::max();

// Places each of `labels` (the shuffled list IDs SelectClusters opened) in a
// bucket of its own, by cuckoo hashing over the layout's public hashes
// (psi::CuckooIndex). Returns, per bucket in bucket order, the label placed
// there or kNoLabel. Client-side only: the placement shows which labels were
// selected. Throws std::invalid_argument if labels repeat or there are more
// than layout.batch_size(), std::out_of_range if a label is
// >= layout.num_labels(), std::runtime_error if the placement fails (psi's
// parameters put that at about 2^-40).
[[nodiscard]] std::vector<std::uint32_t> PlaceLabels(
    const common::pir::BucketLayout& layout,
    std::span<const std::uint32_t> labels);

}  // namespace caracal::client
