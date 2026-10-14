#include "src/server/index/reference_search.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>

namespace caracal::server::index {

std::vector<Neighbor> ReferenceSearch(const Index& index,
                                      const query::Query& query) {
  const std::size_t nprobe = query.nprobe();
  const std::vector<std::float32_t> dist = index.centroid_distances(query);
  std::vector<std::size_t> order(index.num_lists());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + nprobe, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                    });
  order.resize(nprobe);
  return index.search_lists(query, order);
}

}  // namespace caracal::server::index
