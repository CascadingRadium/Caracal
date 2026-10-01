// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

namespace caracal::data {

// A vector's ID is its row index in the VectorTable it came from: 0 .. N-1.
using VectorId = std::uint32_t;

// One cluster: its centroid (a dims()-long float32 vector) and the IDs of the
// vectors assigned to it, i.e. its inverted list. A cluster's centroid ID is
// its position in whatever list of clusters holds it (0 .. M-1); the cluster
// does not store it.
class Cluster {
 public:
  // Throws std::invalid_argument if `centroid` is empty.
  Cluster(std::vector<std::float32_t> centroid, std::vector<VectorId> members);

  [[nodiscard]] std::size_t dims() const noexcept { return centroid_.size(); }

  [[nodiscard]] std::span<const std::float32_t> centroid() const noexcept {
    return centroid_;
  }

  // IDs of the vectors in this cluster.
  [[nodiscard]] std::span<const VectorId> members() const noexcept {
    return members_;
  }

  [[nodiscard]] std::size_t size() const noexcept { return members_.size(); }
  [[nodiscard]] bool empty() const noexcept { return members_.empty(); }

 private:
  std::vector<std::float32_t> centroid_;
  std::vector<VectorId> members_;
};

}  // namespace caracal::data
