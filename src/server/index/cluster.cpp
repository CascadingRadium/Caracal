#include "src/server/index/cluster.hpp"

#include <stdexcept>
#include <utility>

namespace caracal::server::index {

Cluster::Cluster(std::vector<std::float32_t> centroid,
                 std::vector<std::uint32_t> members)
    : centroid_(std::move(centroid)), members_(std::move(members)) {
  if (centroid_.empty()) {
    throw std::invalid_argument("Cluster: centroid must not be empty");
  }
}

}  // namespace caracal::server::index
