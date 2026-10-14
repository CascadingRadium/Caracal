#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/server/index/cluster.hpp"

// File format, all little-endian 4-byte words:
//   NC, N, D                  u32 x 3   lists, vectors, dimension
//   centroids                 f32 x NC*D, row-major, one row per list
//   list sizes                u32 x NC
//   vector IDs                u32 x N   the lists' members, list after list
//   vectors                   f32 x N*D, in the order of the vector IDs above
namespace caracal::server::index::format {

static_assert(std::endian::native == std::endian::little,
              "Index serialization assumes a little-endian host");
static_assert(sizeof(std::float32_t) == 4);
static_assert(sizeof(std::uint32_t) == 4);

using U32 = std::uint32_t;

inline std::size_t CheckedMul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::invalid_argument("Index: serialized sizes overflow");
  }
  return a * b;
}

inline std::size_t CheckedAdd(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::invalid_argument("Index: serialized sizes overflow");
  }
  return a + b;
}

// Total byte size of a serialized index with the given header.
inline std::size_t SerializedSize(std::size_t nc, std::size_t n,
                                  std::size_t d) {
  std::size_t words = 3;                         // NC, N, D
  words = CheckedAdd(words, CheckedMul(nc, d));  // centroids
  words = CheckedAdd(words, nc);                 // list sizes
  words = CheckedAdd(words, n);                  // vector IDs
  words = CheckedAdd(words, CheckedMul(n, d));   // vectors
  return CheckedMul(words, 4);
}

// Throws unless every centroid has `d` values and the clusters' members
// partition the IDs 0 .. n-1 (each in exactly one list).
inline void CheckPartition(std::span<const Cluster> clusters, std::size_t n,
                           std::size_t d) {
  if (clusters.empty()) {
    throw std::invalid_argument("Index: needs at least one cluster");
  }
  std::vector<bool> seen(n);
  std::size_t listed = 0;
  for (const Cluster& cluster : clusters) {
    if (cluster.dims() != d) {
      throw std::invalid_argument(
          "Index: centroid dimension differs from the vectors'");
    }
    for (const std::uint32_t id : cluster.members()) {
      if (id >= n) {
        throw std::invalid_argument("Index: listed ID is not a vector row");
      }
      if (seen[id]) {
        throw std::invalid_argument("Index: vector ID in more than one list");
      }
      seen[id] = true;
      ++listed;
    }
  }
  if (listed != n) {
    throw std::invalid_argument("Index: lists must cover every vector");
  }
}

}  // namespace caracal::server::index::format
