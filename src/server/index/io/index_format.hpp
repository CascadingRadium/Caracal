#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/server/index/cluster.hpp"

// File format, little-endian:
//   NC, N, D                  u32 x 3   lists, vectors, dimension
//   centroids                 f32 x NC*D, row-major, one row per list
//   list sizes                u32 x NC
//   vector IDs                u32 x N   the lists' members, list after list
//   PIR database (src/server/index/pir_database.hpp):
//     E, NP, L                u32 x 3   values per list (0: no PIR database,
//                                       then NP = L = 0), polynomial degree,
//                                       number of primes
//     moduli                  u64 x L   the primes the words are reduced by
//     zero bytes up to the next multiple of kPirAlignment (only if E > 0)
//     words                   u64 x NC*S*L*NP, S = ceil(E / NP) slices per
//                                       list: list after list, slice after
//                                       slice, each a layer-0 plaintext in
//                                       NTT form
//   vectors                   f32 x N*D, in the order of the vector IDs above
namespace caracal::server::index::format {

using U32 = std::uint32_t;
using U64 = std::uint64_t;

// The PIR words start at a multiple of this many bytes from the file start,
// so a page-aligned mapping sees them page-aligned.
inline constexpr std::size_t kPirAlignment = 4096;
// More primes than this in the PIR header means a malformed file.
inline constexpr std::size_t kMaxPirModuli = 16;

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

// The PIR database header: E, NP and L above. All 0 when there is none.
struct PirShape {
  std::size_t element_coeffs = 0;
  std::size_t poly_degree = 0;
  std::size_t num_moduli = 0;
};

// Byte offsets of a serialized index's sections, and its total size.
struct Layout {
  std::size_t centroids = 0;
  std::size_t sizes = 0;
  std::size_t ids = 0;
  std::size_t pir_header = 0;
  std::size_t pir_words = 0;
  std::size_t pir_word_count = 0;
  std::size_t vectors = 0;
  std::size_t total = 0;
};

// The layout of an index with the given NC, N, D and PIR header (whose
// position depends on NC, N and D only). Throws std::invalid_argument if the
// PIR header is inconsistent or a size overflows.
inline Layout ComputeLayout(std::size_t nc, std::size_t n, std::size_t d,
                            const PirShape& pir) {
  const bool none = pir.element_coeffs == 0;
  if (none ? (pir.poly_degree != 0 || pir.num_moduli != 0)
           : (pir.poly_degree == 0 || pir.num_moduli == 0 ||
              pir.num_moduli > kMaxPirModuli)) {
    throw std::invalid_argument("Index: malformed PIR database header");
  }
  Layout layout;
  layout.centroids = 3 * sizeof(U32);
  layout.sizes = CheckedAdd(
      layout.centroids, CheckedMul(CheckedMul(nc, d), sizeof(std::float32_t)));
  layout.ids = CheckedAdd(layout.sizes, CheckedMul(nc, sizeof(U32)));
  layout.pir_header = CheckedAdd(layout.ids, CheckedMul(n, sizeof(U32)));
  const std::size_t header_end =
      CheckedAdd(layout.pir_header,
                 3 * sizeof(U32) + CheckedMul(pir.num_moduli, sizeof(U64)));
  layout.pir_words = header_end;
  if (!none) {
    layout.pir_words = CheckedAdd(header_end, kPirAlignment - 1) /
                       kPirAlignment * kPirAlignment;
    const std::size_t slices =
        (pir.element_coeffs + pir.poly_degree - 1) / pir.poly_degree;
    layout.pir_word_count = CheckedMul(
        CheckedMul(CheckedMul(nc, slices), pir.num_moduli), pir.poly_degree);
  }
  layout.vectors = CheckedAdd(layout.pir_words,
                              CheckedMul(layout.pir_word_count, sizeof(U64)));
  layout.total = CheckedAdd(
      layout.vectors, CheckedMul(CheckedMul(n, d), sizeof(std::float32_t)));
  return layout;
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
