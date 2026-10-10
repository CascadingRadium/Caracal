#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/index/cluster.hpp"

namespace caracal::index {

[[nodiscard]] std::vector<Cluster> ReadClusters(
    std::span<const std::uint8_t> bytes);
[[nodiscard]] std::size_t VectorsDims(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::size_t VectorsOffset(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::span<const std::uint32_t> VectorIDs(
    std::span<const std::uint8_t> bytes);

}  // namespace caracal::index
