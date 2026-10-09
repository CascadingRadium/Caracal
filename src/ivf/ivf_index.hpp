#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/data/cluster.hpp"
#include "src/data/vector_table.hpp"
#include "src/io/read_io.hpp"

namespace caracal::index {

// One search result: a vector ID and its squared Euclidean distance.
struct Neighbor {
  data::VectorId id;
  std::float32_t distance;
};

// One centroid-distance result: a list (centroid) ID and the squared
// Euclidean distance from the query to that list's centroid.
struct CentroidDistance {
  std::size_t list_id;
  std::float32_t distance;
};

// An inverted-file (IVF) index: M centroids, one list of vector IDs per
// centroid, and the vectors themselves. List ID j is centroid ID j, the j-th
// cluster passed to the constructor. Vector ID i is row i of vectors().
//
// Serialized form (see serialize()), all values little-endian, integers
// uint32, floats IEEE-754 binary32:
//
//   NC                     number of centroids (lists)
//   N                      number of vectors
//   D                      dimension
//   centroids [NC * D]     row-major, list 0 first
//   list sizes [NC]        n_0 .. n_{NC-1}, summing to N
//   vector IDs [N]         list 0's n_0 IDs, then list 1's n_1 IDs, ...
//   vectors [N * D]        row-major in vector-ID order: vector 0, vector 1,
//                          ..., vector N-1 (independent of the lists)
//
// The index is move-only (it holds every vector).
class Index {
 public:
  // Takes ownership of the clusters and of the vectors they index. The
  // clusters' members must partition the table's rows: every ID
  // 0 .. vectors.size()-1 in exactly one list. Throws std::invalid_argument if
  // `clusters` is empty, any centroid's dimension differs from the table's, or
  // the members do not partition the rows.
  Index(std::vector<data::Cluster> clusters, data::VectorTable&& vectors);

  // Rebuilds an index from bytes produced by serialize(). Throws
  // std::invalid_argument if the bytes are malformed or truncated.
  explicit Index(std::span<const std::uint8_t> bytes);

  // Reads the index file at `path` (written by serialize()). The index opens
  // the file itself and keeps it for its lifetime. With kMap (default) the
  // vectors block is used in place from the mapping and only the metadata
  // (header, centroids, list sizes, vector IDs) is copied; with kCopy the
  // file is read into memory and the vectors are used in place from that
  // copy. Throws std::runtime_error if the file cannot be read,
  // std::invalid_argument if the bytes are malformed or the vectors block is
  // not 4-byte aligned in memory.
  explicit Index(const std::filesystem::path& path,
                 io::ReadMode mode = io::ReadMode::kMap);

  Index(const Index&) = delete;
  Index& operator=(const Index&) = delete;
  Index(Index&&) noexcept = default;
  Index& operator=(Index&&) noexcept = default;
  ~Index() = default;

  // Number of lists (M, the number of centroids).
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return clusters_.size();
  }
  [[nodiscard]] std::size_t dims() const noexcept { return vectors_.dims(); }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return vectors_.size();
  }

  // The indexed vectors; row i is vector ID i.
  [[nodiscard]] const data::VectorTable& vectors() const noexcept {
    return vectors_;
  }

  // Centroid of list `list_id`. Throws std::out_of_range if
  // list_id >= num_lists().
  [[nodiscard]] std::span<const std::float32_t> centroid(
      std::size_t list_id) const;

  // Vector IDs in list `list_id`. Throws std::out_of_range if
  // list_id >= num_lists().
  [[nodiscard]] std::span<const data::VectorId> list(std::size_t list_id) const;

  [[nodiscard]] std::size_t list_size(std::size_t list_id) const;

  // Fine-grained step: the squared distance from `query` to every centroid,
  // and nothing else. Entry j is list j (real list IDs, in order). This is
  // Panther's step 2 in plaintext. Throws std::invalid_argument if
  // query.size() != dims().
  [[nodiscard]] std::vector<CentroidDistance> centroid_distances(
      std::span<const std::float32_t> query) const;

  // IDs of the `nprobe` lists whose centroids are nearest to `query`, nearest
  // first (ties broken by lower list ID). Throws std::invalid_argument if
  // query.size() != dims() or nprobe is 0 or greater than num_lists().
  [[nodiscard]] std::vector<std::size_t> probe(
      std::span<const std::float32_t> query, std::size_t nprobe) const;

  // IVF-Flat search: scans the `nprobe` nearest lists, computes the exact
  // squared distance from `query` to each listed vector, and returns the `k`
  // nearest, nearest first (ties broken by lower ID). Returns fewer than k
  // results if the probed lists hold fewer vectors. Throws
  // std::invalid_argument if query.size() != dims(), k is 0, or nprobe is out
  // of range.
  [[nodiscard]] std::vector<Neighbor> search(
      std::span<const std::float32_t> query, std::size_t nprobe,
      std::size_t k) const;

  // The scan step of search(), over lists chosen by the caller: computes the
  // exact squared distance from `query` to every vector in the given lists
  // and returns the `k` nearest, nearest first (ties broken by lower ID).
  // search() is probe() followed by this. Throws std::invalid_argument if
  // query.size() != dims() or k is 0, and std::out_of_range if a list ID is
  // >= num_lists().
  [[nodiscard]] std::vector<Neighbor> search_lists(
      std::span<const std::float32_t> query,
      std::span<const std::size_t> list_ids, std::size_t k) const;

  // The bytes described in the class comment, ready to write to disk. Throws
  // std::length_error if NC, N or D does not fit in uint32.
  [[nodiscard]] std::vector<std::uint8_t> serialize() const;

 private:
  struct Parts {
    std::vector<data::Cluster> clusters;
    data::VectorTable vectors;
  };

  explicit Index(Parts&& parts);
  static Parts Load(const std::filesystem::path& path, io::ReadMode mode);
  // Copies the vectors if `owner` is null, otherwise borrows them in place.
  static Parts Parse(std::span<const std::uint8_t> bytes,
                     std::shared_ptr<const void> owner);

  const data::Cluster& at(std::size_t list_id) const;

  std::vector<data::Cluster> clusters_;
  data::VectorTable vectors_;
};

}  // namespace caracal::index
