// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/data/cluster.hpp"
#include "src/data/vector_table.hpp"

// Splits coarse clusters into many small ones with a hard size cap, giving
// the shape Panther / SANNS use (many clusters of at most m points, so every
// padded PIR item is small). It stands in for SANNS's own capped clustering
// (OpenPanther experimental/panther/k-means/sanns_kmeans.py): same shape, so
// the same secure-computation costs, but chunks are cut inside coarse
// k-means clusters rather than found globally.
namespace caracal::algo {

struct CappedClustersOptions {
  // Hard cap on points per output cluster (Panther's m; 20 for SIFT).
  std::size_t max_points = 20;
  // Desired total number of output clusters (Panther's t). Each coarse
  // cluster of s points becomes max(ceil(s / max_points),
  // round(s * target_clusters / n)) chunks, so the total lands near this.
  // 0: as few as the cap allows.
  std::size_t target_clusters = 0;
  // Rounds of capacity-respecting k-means inside each coarse cluster.
  std::size_t iterations = 5;
};

// Splits each of `coarse` (clusters of `table`, e.g. from KMeans::fit) into
// chunks of at most max_points members. Inside a coarse cluster, chunk
// centers start at evenly spaced members; each round assigns points, most
// confident first, to their nearest center that still has room, then moves
// each center to its members' mean. Output: every input vector in exactly
// one chunk, members ascending, centroid = mean of members, no empty chunk.
// Deterministic. Throws std::invalid_argument if max_points or iterations is
// 0, or a member ID is out of range for `table`.
[[nodiscard]] std::vector<data::Cluster> SplitCapped(
    const std::vector<data::Cluster>& coarse, const data::VectorTable& table,
    const CappedClustersOptions& options);

}  // namespace caracal::algo
