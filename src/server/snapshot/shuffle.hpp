#pragma once

#include <cstdint>
#include <vector>

#include "src/common/util/random.hpp"
#include "src/server/index/list_buckets.hpp"

namespace caracal::server::snapshot {

[[nodiscard]] std::vector<std::uint32_t> ShuffleWithinBuckets(
    const index::ListBuckets& buckets, common::util::AesCtrRng& rng);

}  // namespace caracal::server::snapshot
