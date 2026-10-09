#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "src/index/cluster.hpp"
#include "src/index/corpus.hpp"

namespace caracal::index {

// Reads the parts of an index file (the format is in index_format.hpp) from
// its bytes. Both throw std::invalid_argument if the bytes are not a valid
// index; ReadClusters also checks that the lists partition the vectors.

// Copies the centroids and lists out of `bytes` into Clusters.
[[nodiscard]] std::vector<Cluster> ReadClusters(
    std::span<const std::uint8_t> bytes);

// A view of the vectors block inside `bytes`, without copying. `bytes` must
// outlive the Corpus.
[[nodiscard]] Corpus ViewCorpus(std::span<const std::uint8_t> bytes);

}  // namespace caracal::index
