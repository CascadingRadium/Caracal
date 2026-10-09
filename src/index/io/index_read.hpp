#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "src/index/cluster.hpp"
#include "src/index/corpus.hpp"

namespace caracal::index {

[[nodiscard]] std::vector<Cluster> ReadClusters(
    std::span<const std::uint8_t> bytes);
[[nodiscard]] Corpus ViewCorpus(std::span<const std::uint8_t> bytes);

}  // namespace caracal::index
