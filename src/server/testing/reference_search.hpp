#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/list_buckets.hpp"

namespace caracal::server::testing {

struct Neighbor {
  std::uint32_t id;
  std::float32_t distance;
};

[[nodiscard]] std::vector<Neighbor> ReferenceSearch(
    std::span<const index::Cluster> clusters, const index::Corpus& corpus,
    std::span<const std::float32_t> query, std::size_t nprobe, std::size_t k);

[[nodiscard]] std::vector<Neighbor> ReferenceSearch(
    std::span<const index::Cluster> clusters, const index::ListBuckets& buckets,
    const index::Corpus& corpus, std::span<const std::float32_t> query,
    std::size_t nprobe, std::size_t k);

}  // namespace caracal::server::testing
