// SPDX-License-Identifier: Apache-2.0
#include "src/algo/kmeans.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/data/cluster.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"

namespace {

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,         \
                   __LINE__, #cond);                                      \
      std::exit(1);                                                       \
    }                                                                     \
  } while (false)

using caracal::algo::KMeans;
using caracal::algo::KMeansOptions;
using caracal::data::Cluster;
using caracal::data::VectorGenerator;
using caracal::data::VectorId;
using caracal::data::VectorTable;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// Checks the partition contract: M non-empty clusters, every ID 0..N-1 in
// exactly one of them, IDs ascending within a cluster, centroid = mean.
void CheckPartition(const std::vector<Cluster>& clusters,
                    const VectorTable& table, std::size_t m) {
  CHECK(clusters.size() == m);
  std::vector<int> seen(table.size(), 0);
  for (const Cluster& cluster : clusters) {
    CHECK(!cluster.empty());
    CHECK(cluster.dims() == table.dims());

    std::vector<double> mean(table.dims(), 0.0);
    VectorId previous = 0;
    bool first = true;
    for (const VectorId id : cluster.members()) {
      CHECK(id < table.size());
      ++seen[id];
      CHECK(first || id > previous);
      previous = id;
      first = false;
      const auto row = table.row(id);
      for (std::size_t k = 0; k < table.dims(); ++k) {
        mean[k] += row[k];
      }
    }
    for (std::size_t k = 0; k < table.dims(); ++k) {
      mean[k] /= static_cast<double>(cluster.size());
      CHECK(std::abs(mean[k] - cluster.centroid()[k]) < 1e-4);
    }
  }
  for (const int count : seen) {
    CHECK(count == 1);
  }
}

// Three tight blobs far apart in 2-D, 50 vectors each, stored blob by blob:
// IDs 0-49 around (0, 0), 50-99 around (100, 0), 100-149 around (0, 100).
VectorTable ThreeBlobs() {
  const float centers[3][2] = {{0.0F, 0.0F}, {100.0F, 0.0F}, {0.0F, 100.0F}};
  std::vector<std::float32_t> values;
  for (const auto& center : centers) {
    for (int i = 0; i < 50; ++i) {
      const float jitter_x = static_cast<float>(i % 7) * 0.1F;
      const float jitter_y = static_cast<float>(i % 5) * 0.1F;
      values.push_back(static_cast<std::float32_t>(center[0] + jitter_x));
      values.push_back(static_cast<std::float32_t>(center[1] + jitter_y));
    }
  }
  return VectorTable(2, std::move(values));
}

void TestRecoversSeparatedBlobs() {
  const VectorTable table = ThreeBlobs();
  const auto clusters = KMeans({.num_clusters = 3}).fit(table);
  CheckPartition(clusters, table, 3);

  // Each cluster is exactly one blob: 50 members, contiguous ID range.
  for (const Cluster& cluster : clusters) {
    CHECK(cluster.size() == 50);
    const VectorId first = cluster.members().front();
    CHECK(first % 50 == 0);
    CHECK(cluster.members().back() == first + 49);
  }
}

void TestPartitionOnRandomData() {
  const VectorTable table(VectorGenerator(16, 2000));
  const auto clusters = KMeans({.num_clusters = 20}).fit(table);
  CheckPartition(clusters, table, 20);
}

void TestOneClusterPerVector() {
  const VectorTable table(VectorGenerator(4, 30));
  const auto clusters = KMeans({.num_clusters = 30}).fit(table);
  CheckPartition(clusters, table, 30);
  for (const Cluster& cluster : clusters) {
    CHECK(cluster.size() == 1);
  }
}

void TestDeterministicPerSeed() {
  const VectorTable table(VectorGenerator(8, 500));
  const auto a = KMeans({.num_clusters = 10, .seed = 3}).fit(table);
  const auto b = KMeans({.num_clusters = 10, .seed = 3}).fit(table);
  CHECK(a.size() == b.size());
  for (std::size_t j = 0; j < a.size(); ++j) {
    CHECK(std::vector<VectorId>(a[j].members().begin(), a[j].members().end()) ==
          std::vector<VectorId>(b[j].members().begin(), b[j].members().end()));
  }
}

void TestRejectsBadOptions() {
  CHECK(Throws<std::invalid_argument>([] { KMeans({.num_clusters = 0}); }));
  CHECK(Throws<std::invalid_argument>(
      [] { KMeans({.num_clusters = 2, .max_iterations = 0}); }));

  const VectorTable table(VectorGenerator(4, 10));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)KMeans({.num_clusters = 11}).fit(table); }));
}

// The proof-of-concept size: 100,000 x 128, M = 316 (about sqrt(N)).
void TestHundredThousandVectors() {
  const VectorTable table(VectorGenerator(128, 100'000));
  const auto start = std::chrono::steady_clock::now();
  const auto clusters =
      KMeans({.num_clusters = 316, .max_iterations = 10}).fit(table);
  const auto seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  CheckPartition(clusters, table, 316);

  std::size_t smallest = table.size();
  std::size_t largest = 0;
  for (const Cluster& cluster : clusters) {
    smallest = std::min(smallest, cluster.size());
    largest = std::max(largest, cluster.size());
  }
  std::printf("100k x 128, M=316, 10 iterations: %.2f s, cluster sizes %zu..%zu\n",
              seconds, smallest, largest);
}

}  // namespace

int main() {
  TestRecoversSeparatedBlobs();
  TestPartitionOnRandomData();
  TestOneClusterPerVector();
  TestDeterministicPerSeed();
  TestRejectsBadOptions();
  TestHundredThousandVectors();
  std::puts("kmeans_test: all checks passed");
  return 0;
}
