// SPDX-License-Identifier: Apache-2.0
#include "src/ivf/ivf_index.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "src/data/distance.hpp"

namespace caracal::ivf {

using data::Cluster;
using data::VectorId;
using data::VectorTable;

namespace {

// The on-disk format is little-endian IEEE-754; these hold on every platform
// Caracal targets, and memcpy-ing native values is then exactly the format.
static_assert(std::endian::native == std::endian::little,
              "IvfIndex serialization assumes a little-endian host");
static_assert(sizeof(std::float32_t) == 4);
static_assert(sizeof(VectorId) == 4);

using U32 = std::uint32_t;

// a * b, throwing std::invalid_argument on size_t overflow.
std::size_t CheckedMul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::invalid_argument("IvfIndex: serialized sizes overflow");
  }
  return a * b;
}

std::size_t CheckedAdd(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::invalid_argument("IvfIndex: serialized sizes overflow");
  }
  return a + b;
}

// Total byte size of a serialized index with the given header.
std::size_t SerializedSize(std::size_t nc, std::size_t n, std::size_t d) {
  std::size_t words = 3;                         // NC, N, D
  words = CheckedAdd(words, CheckedMul(nc, d));  // centroids
  words = CheckedAdd(words, nc);                 // list sizes
  words = CheckedAdd(words, n);                  // vector IDs
  words = CheckedAdd(words, CheckedMul(n, d));   // vectors
  return CheckedMul(words, 4);
}

// Appends trivially copyable values to a pre-sized byte buffer.
class ByteWriter {
 public:
  explicit ByteWriter(std::size_t size) : bytes_(size) {}

  template <typename T>
  void Put(const T& value) {
    PutRaw(&value, sizeof(T));
  }

  template <typename T>
  void PutAll(std::span<const T> values) {
    static_assert(std::is_trivially_copyable_v<T>);
    PutRaw(values.data(), values.size_bytes());
  }

  std::vector<std::uint8_t> Take() && { return std::move(bytes_); }

 private:
  void PutRaw(const void* src, std::size_t n) {
    std::memcpy(bytes_.data() + pos_, src, n);
    pos_ += n;
  }

  std::vector<std::uint8_t> bytes_;
  std::size_t pos_ = 0;
};

// Reads trivially copyable values from a byte span, refusing to run past it.
class ByteReader {
 public:
  explicit ByteReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  template <typename T>
  T Get() {
    T value;
    GetRaw(&value, sizeof(T));
    return value;
  }

  template <typename T>
  void GetAll(std::span<T> out) {
    static_assert(std::is_trivially_copyable_v<T>);
    GetRaw(out.data(), out.size_bytes());
  }

 private:
  void GetRaw(void* dst, std::size_t n) {
    if (bytes_.size() - pos_ < n) {
      throw std::invalid_argument("IvfIndex: serialized bytes are truncated");
    }
    std::memcpy(dst, bytes_.data() + pos_, n);
    pos_ += n;
  }

  std::span<const std::uint8_t> bytes_;
  std::size_t pos_ = 0;
};

}  // namespace

IvfIndex::IvfIndex(std::vector<Cluster> clusters, VectorTable&& vectors)
    : clusters_(std::move(clusters)), vectors_(std::move(vectors)) {
  if (clusters_.empty()) {
    throw std::invalid_argument("IvfIndex: needs at least one cluster");
  }
  const std::size_t n = vectors_.size();
  std::vector<bool> seen(n);
  std::size_t listed = 0;
  for (const Cluster& cluster : clusters_) {
    if (cluster.dims() != vectors_.dims()) {
      throw std::invalid_argument(
          "IvfIndex: centroid dimension differs from the vectors'");
    }
    for (const VectorId id : cluster.members()) {
      if (id >= n) {
        throw std::invalid_argument("IvfIndex: listed ID is not a vector row");
      }
      if (seen[id]) {
        throw std::invalid_argument(
            "IvfIndex: vector ID in more than one list");
      }
      seen[id] = true;
      ++listed;
    }
  }
  if (listed != n) {
    throw std::invalid_argument("IvfIndex: lists must cover every vector");
  }
}

IvfIndex::IvfIndex(std::span<const std::uint8_t> bytes)
    : IvfIndex(Parse(bytes, nullptr)) {}

IvfIndex IvfIndex::FromMapped(std::span<const std::uint8_t> bytes,
                              std::shared_ptr<const void> owner) {
  if (owner == nullptr) {
    throw std::invalid_argument("IvfIndex::FromMapped: owner must not be null");
  }
  return IvfIndex(Parse(bytes, std::move(owner)));
}

IvfIndex::IvfIndex(Parts&& parts)
    : IvfIndex(std::move(parts.clusters), std::move(parts.vectors)) {}

IvfIndex::Parts IvfIndex::Parse(std::span<const std::uint8_t> bytes,
                                std::shared_ptr<const void> owner) {
  ByteReader reader(bytes);
  const std::size_t nc = reader.Get<U32>();
  const std::size_t n = reader.Get<U32>();
  const std::size_t d = reader.Get<U32>();
  if (nc == 0 || n == 0 || d == 0) {
    throw std::invalid_argument("IvfIndex: NC, N and D must all be > 0");
  }
  // An exact size match before any allocation also bounds memory use by the
  // input size.
  if (bytes.size() != SerializedSize(nc, n, d)) {
    throw std::invalid_argument(
        "IvfIndex: byte length does not match the NC, N, D header");
  }

  std::vector<std::float32_t> centroids(nc * d);
  reader.GetAll(std::span<std::float32_t>(centroids));

  std::vector<U32> sizes(nc);
  reader.GetAll(std::span<U32>(sizes));
  std::size_t total = 0;
  for (const U32 size : sizes) {
    total += size;  // nc * 2^32 fits in size_t because nc < 2^32
  }
  if (total != n) {
    throw std::invalid_argument("IvfIndex: list sizes do not sum to N");
  }

  std::vector<VectorId> ids(n);
  reader.GetAll(std::span<VectorId>(ids));

  // Vectors are stored in ID order, so the block is the table as-is: copied,
  // or viewed in place when there is an owner. Bad or duplicate IDs are
  // rejected by the constructor.
  VectorTable vectors = [&] {
    if (owner == nullptr) {
      std::vector<std::float32_t> rows(n * d);
      reader.GetAll(std::span<std::float32_t>(rows));
      return VectorTable(d, std::move(rows));
    }
    // The size check above guarantees the block is the last n*d floats.
    const std::uint8_t* start =
        bytes.data() + (bytes.size() - n * d * sizeof(std::float32_t));
    if (reinterpret_cast<std::uintptr_t>(start) % alignof(std::float32_t) !=
        0) {
      throw std::invalid_argument(
          "IvfIndex: vectors block is not 4-byte aligned in memory");
    }
    // These bytes are binary32 values written by serialize(); read in place.
    const auto* floats = reinterpret_cast<const std::float32_t*>(start);
    return VectorTable(d, std::span<const std::float32_t>(floats, n * d),
                       std::move(owner));
  }();

  std::vector<Cluster> clusters;
  clusters.reserve(nc);
  std::size_t offset = 0;
  for (std::size_t j = 0; j < nc; ++j) {
    clusters.emplace_back(
        std::vector<std::float32_t>(centroids.begin() + j * d,
                                    centroids.begin() + (j + 1) * d),
        std::vector<VectorId>(ids.begin() + offset,
                              ids.begin() + offset + sizes[j]));
    offset += sizes[j];
  }
  return Parts{std::move(clusters), std::move(vectors)};
}

std::vector<std::uint8_t> IvfIndex::serialize() const {
  const std::size_t nc = num_lists();
  const std::size_t n = num_vectors();
  const std::size_t d = dims();
  constexpr std::size_t kMax = std::numeric_limits<U32>::max();
  if (nc > kMax || n > kMax || d > kMax) {
    throw std::length_error("IvfIndex::serialize: NC, N or D exceeds uint32");
  }

  ByteWriter writer(SerializedSize(nc, n, d));
  writer.Put(static_cast<U32>(nc));
  writer.Put(static_cast<U32>(n));
  writer.Put(static_cast<U32>(d));
  for (const Cluster& cluster : clusters_) {
    writer.PutAll(cluster.centroid());
  }
  for (const Cluster& cluster : clusters_) {
    writer.Put(static_cast<U32>(cluster.size()));
  }
  for (const Cluster& cluster : clusters_) {
    writer.PutAll(cluster.members());
  }
  for (std::size_t i = 0; i < n; ++i) {
    writer.PutAll(vectors_.row(i));
  }
  return std::move(writer).Take();
}

const Cluster& IvfIndex::at(std::size_t list_id) const {
  if (list_id >= clusters_.size()) {
    throw std::out_of_range("IvfIndex: list ID out of range");
  }
  return clusters_[list_id];
}

std::span<const std::float32_t> IvfIndex::centroid(std::size_t list_id) const {
  return at(list_id).centroid();
}

std::span<const VectorId> IvfIndex::list(std::size_t list_id) const {
  return at(list_id).members();
}

std::size_t IvfIndex::list_size(std::size_t list_id) const {
  return at(list_id).size();
}

std::vector<CentroidDistance> IvfIndex::centroid_distances(
    std::span<const std::float32_t> query) const {
  if (query.size() != dims()) {
    throw std::invalid_argument(
        "IvfIndex::centroid_distances: query size must equal dims");
  }
  std::vector<CentroidDistance> out(clusters_.size());
  for (std::size_t j = 0; j < clusters_.size(); ++j) {
    out[j] = {j, data::L2Squared(query, clusters_[j].centroid())};
  }
  return out;
}

std::vector<std::size_t> IvfIndex::probe(std::span<const std::float32_t> query,
                                         std::size_t nprobe) const {
  if (query.size() != dims()) {
    throw std::invalid_argument("IvfIndex::probe: query size must equal dims");
  }
  if (nprobe == 0 || nprobe > clusters_.size()) {
    throw std::invalid_argument("IvfIndex::probe: nprobe out of range");
  }

  std::vector<std::float32_t> dist(clusters_.size());
  for (const CentroidDistance& cd : centroid_distances(query)) {
    dist[cd.list_id] = cd.distance;
  }

  std::vector<std::size_t> order(clusters_.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + nprobe, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                    });
  order.resize(nprobe);
  return order;
}

std::vector<Neighbor> IvfIndex::search(std::span<const std::float32_t> query,
                                       std::size_t nprobe,
                                       std::size_t k) const {
  if (k == 0) {
    throw std::invalid_argument("IvfIndex::search: k must be > 0");
  }
  return search_lists(query, probe(query, nprobe), k);
}

std::vector<Neighbor> IvfIndex::search_lists(
    std::span<const std::float32_t> query,
    std::span<const std::size_t> list_ids, std::size_t k) const {
  if (query.size() != dims()) {
    throw std::invalid_argument(
        "IvfIndex::search_lists: query size must equal dims");
  }
  if (k == 0) {
    throw std::invalid_argument("IvfIndex::search_lists: k must be > 0");
  }

  std::vector<Neighbor> candidates;
  for (const std::size_t list_id : list_ids) {
    for (const VectorId id : at(list_id).members()) {
      candidates.push_back({id, vectors_.l2_squared(id, query)});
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

}  // namespace caracal::ivf
