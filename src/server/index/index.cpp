#include "src/server/index/index.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/common/io/read_io.hpp"
#include "src/common/util/distance.hpp"
#include "src/server/index/io/index_read.hpp"

namespace caracal::server::index {

namespace {

Corpus OpenCorpus(const std::filesystem::path& path,
                  std::vector<Cluster>& clusters) {
  common::io::ReadIO file(path, common::io::ReadMode::kMap);
  clusters = ReadClusters(file.bytes());
  const std::size_t dims = VectorsDims(file.bytes());
  const std::size_t offset = VectorsOffset(file.bytes());
  const std::span<const std::uint32_t> ids = VectorIDs(file.bytes());
  return Corpus(std::move(file), dims, offset, ids);
}

}  // namespace

Index::Index(const std::filesystem::path& path)
    : corpus_(OpenCorpus(path, clusters_)) {}

const Cluster& Index::at(std::size_t list_id) const {
  if (list_id >= clusters_.size()) {
    throw std::out_of_range("Index: list ID out of range");
  }
  return clusters_[list_id];
}

std::span<const std::float32_t> Index::centroid(std::size_t list_id) const {
  return at(list_id).centroid();
}

std::span<const std::uint32_t> Index::list(std::size_t list_id) const {
  return at(list_id).members();
}

std::size_t Index::list_size(std::size_t list_id) const {
  return at(list_id).size();
}

std::vector<std::float32_t> Index::centroid_distances(
    const query::Query& query) const {
  std::vector<std::float32_t> out(clusters_.size());
  for (std::size_t j = 0; j < clusters_.size(); ++j) {
    out[j] = common::util::L2Squared(query.vector(), clusters_[j].centroid());
  }
  return out;
}

std::vector<std::size_t> Index::probe(const query::Query& query) const {
  const std::size_t nprobe = query.nprobe();
  const std::vector<std::float32_t> dist = centroid_distances(query);

  std::vector<std::size_t> order(clusters_.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + nprobe, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                    });
  order.resize(nprobe);
  return order;
}

std::vector<Neighbor> Index::search(const query::Query& query) const {
  return search_lists(query, probe(query));
}

std::vector<Neighbor> Index::search_lists(
    const query::Query& query, std::span<const std::size_t> list_ids) const {
  std::vector<Neighbor> candidates;
  for (const std::size_t list_id : list_ids) {
    for (const std::uint32_t id : at(list_id).members()) {
      candidates.push_back(
          {id, common::util::L2Squared(corpus_.vector(id), query.vector())});
    }
  }

  const std::size_t keep = std::min(query.k(), candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + keep,
                    candidates.end(), [](const Neighbor& a, const Neighbor& b) {
                      return a.distance != b.distance ? a.distance < b.distance
                                                      : a.id < b.id;
                    });
  candidates.resize(keep);
  return candidates;
}

}  // namespace caracal::server::index
