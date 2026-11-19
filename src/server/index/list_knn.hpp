#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/server/index/cluster.hpp"

namespace caracal::server::index {

struct ListNeighbor {
  std::float32_t squared_distance;
  std::uint32_t list;
};

[[nodiscard]] std::vector<ListNeighbor> NearestLists(
    std::span<const Cluster> clusters, std::size_t m);

}  // namespace caracal::server::index
