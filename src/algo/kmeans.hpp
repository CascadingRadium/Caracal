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

namespace caracal::algo {

struct KMeansOptions {
  // Number of clusters M. Must be at least 1 and at most the table size.
  std::size_t num_clusters = 0;
  // Upper bound on Lloyd iterations. Stops earlier once no vector changes
  // cluster.
  std::size_t max_iterations = 25;
  // Seed for k-means++ initialization; same seed and table, same result.
  std::uint64_t seed = 42;
};

// Clusters a VectorTable under squared Euclidean distance: k-means++ seeding,
// then Lloyd iterations.
class KMeans {
 public:
  // Throws std::invalid_argument if num_clusters or max_iterations is zero.
  explicit KMeans(KMeansOptions options);

  [[nodiscard]] const KMeansOptions& options() const noexcept {
    return options_;
  }

  // Returns exactly num_clusters clusters. Cluster i has centroid ID i. Every
  // vector ID 0 .. table.size()-1 appears in exactly one cluster, in ascending
  // order within its cluster, and no cluster is empty: a cluster left empty
  // during an iteration takes the vector farthest from its centroid. Each
  // centroid is the mean of its members.
  //
  // Throws std::invalid_argument if num_clusters > table.size(), and
  // std::length_error if the table has more rows than a VectorId can index.
  [[nodiscard]] std::vector<data::Cluster> fit(
      const data::VectorTable& table) const;

 private:
  KMeansOptions options_;
};

}  // namespace caracal::algo
