#include "src/server/testing/reference_search.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "src/common/util/distance.hpp"

namespace caracal::server::testing {

namespace {

std::vector<Neighbor> Search(std::span<const index::Cluster> clusters,
                             const index::ListBuckets* buckets,
                             const index::Corpus& corpus,
                             std::span<const std::float32_t> query,
                             std::size_t nprobe, std::size_t k) {
  if (query.size() != corpus.dims()) {
    throw std::invalid_argument("query size must equal dims");
  }
  if (nprobe == 0 || nprobe > clusters.size()) {
    throw std::invalid_argument("nprobe out of range");
  }
  if (k == 0) {
    throw std::invalid_argument("k must be > 0");
  }
  std::vector<std::float32_t> dist(clusters.size());
  for (std::size_t j = 0; j < clusters.size(); ++j) {
    dist[j] = common::util::L2Squared(query, clusters[j].centroid());
  }
  std::vector<std::size_t> order(clusters.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + nprobe, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                    });
  order.resize(nprobe);
  if (buckets != nullptr) {
    std::vector<bool> taken(buckets->layout().num_buckets(), false);
    std::erase_if(order, [&](std::size_t list_id) {
      const std::uint32_t bucket = buckets->bucket_of()[list_id];
      const bool drop = taken[bucket];
      taken[bucket] = true;
      return drop;
    });
  }

  std::vector<Neighbor> candidates;
  for (const std::size_t list_id : order) {
    for (const std::uint32_t id : clusters[list_id].members()) {
      candidates.push_back(
          {id, common::util::L2Squared(corpus.vector(id), query)});
    }
  }
  const std::size_t keep = std::min(k, candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + keep,
                    candidates.end(), [](const Neighbor& a, const Neighbor& b) {
                      return a.distance != b.distance ? a.distance < b.distance
                                                      : a.id < b.id;
                    });
  candidates.resize(keep);
  return candidates;
}

}  // namespace

std::vector<Neighbor> ReferenceSearch(std::span<const index::Cluster> clusters,
                                      const index::Corpus& corpus,
                                      std::span<const std::float32_t> query,
                                      std::size_t nprobe, std::size_t k) {
  return Search(clusters, nullptr, corpus, query, nprobe, k);
}

std::vector<Neighbor> ReferenceSearch(std::span<const index::Cluster> clusters,
                                      const index::ListBuckets& buckets,
                                      const index::Corpus& corpus,
                                      std::span<const std::float32_t> query,
                                      std::size_t nprobe, std::size_t k) {
  if (buckets.layout().num_lists() != clusters.size()) {
    throw std::invalid_argument("buckets are for another list count");
  }
  return Search(clusters, &buckets, corpus, query, nprobe, k);
}

}  // namespace caracal::server::testing
