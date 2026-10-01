// SPDX-License-Identifier: Apache-2.0
#include "src/data/cluster.hpp"

#include <stdexcept>
#include <utility>

namespace caracal::data {

Cluster::Cluster(std::vector<std::float32_t> centroid,
                 std::vector<VectorId> members)
    : centroid_(std::move(centroid)), members_(std::move(members)) {
  if (centroid_.empty()) {
    throw std::invalid_argument("Cluster: centroid must not be empty");
  }
}

}  // namespace caracal::data
