#include "src/server/index/kmeans.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/util/random.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/pack_layout.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::util::UniformTable;
using caracal::server::index::Cluster;
using caracal::server::index::Corpus;
using caracal::server::index::KMeans;
using caracal::server::index::KMeansOptions;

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
void CheckPartition(const std::vector<Cluster>& clusters, const Corpus& table,
                    std::size_t m) {
  CHECK(clusters.size() == m);
  std::vector<int> seen(table.size(), 0);
  for (const Cluster& cluster : clusters) {
    CHECK(!cluster.empty());
    CHECK(cluster.dims() == table.dims());

    std::vector<double> mean(table.dims(), 0.0);
    std::uint32_t previous = 0;
    bool first = true;
    for (const std::uint32_t id : cluster.members()) {
      CHECK(id < table.size());
      ++seen[id];
      CHECK(first || id > previous);
      previous = id;
      first = false;
      const auto row = table.vector(id);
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
  // Balanced: every list has floor(n / m) or ceil(n / m) points.
  const std::size_t small = table.size() / m;
  for (const Cluster& cluster : clusters) {
    CHECK(cluster.size() == small ||
          (table.size() % m != 0 && cluster.size() == small + 1));
  }
}

// Three tight blobs far apart in 2-D, 50 vectors each, stored blob by blob:
// IDs 0-49 around (0, 0), 50-99 around (100, 0), 100-149 around (0, 100).
std::vector<std::float32_t> ThreeBlobs() {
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
  return values;
}

void TestRecoversSeparatedBlobs() {
  const auto table_values = ThreeBlobs();
  const Corpus table = Corpus::CreateTemp(2, table_values);
  const auto clusters = KMeans({.num_clusters = 3}).fit(table);
  CheckPartition(clusters, table, 3);

  // Each cluster is exactly one blob: 50 members, contiguous ID range.
  for (const Cluster& cluster : clusters) {
    CHECK(cluster.size() == 50);
    const std::uint32_t first = cluster.members().front();
    CHECK(first % 50 == 0);
    CHECK(cluster.members().back() == first + 49);
  }
}

void TestPartitionOnRandomData() {
  const auto table_values = UniformTable(16, 2000);
  const Corpus table = Corpus::CreateTemp(16, table_values);
  const auto clusters = KMeans({.num_clusters = 20}).fit(table);
  CheckPartition(clusters, table, 20);
}

void TestOneClusterPerVector() {
  const auto table_values = UniformTable(4, 30);
  const Corpus table = Corpus::CreateTemp(4, table_values);
  const auto clusters = KMeans({.num_clusters = 30}).fit(table);
  CheckPartition(clusters, table, 30);
  for (const Cluster& cluster : clusters) {
    CHECK(cluster.size() == 1);
  }
}

void TestDeterministicPerSeed() {
  const auto table_values = UniformTable(8, 500);
  const Corpus table = Corpus::CreateTemp(8, table_values);
  const auto a = KMeans({.num_clusters = 10, .seed = 3}).fit(table);
  const auto b = KMeans({.num_clusters = 10, .seed = 3}).fit(table);
  CHECK(a.size() == b.size());
  for (std::size_t j = 0; j < a.size(); ++j) {
    CHECK(std::vector<std::uint32_t>(a[j].members().begin(),
                                     a[j].members().end()) ==
          std::vector<std::uint32_t>(b[j].members().begin(),
                                     b[j].members().end()));
  }
}

void TestRejectsBadOptions() {
  CHECK(Throws<std::invalid_argument>([] { KMeans({.num_clusters = 0}); }));
  CHECK(Throws<std::invalid_argument>(
      [] { KMeans({.num_clusters = 2, .max_iterations = 0}); }));
  CHECK(Throws<std::invalid_argument>(
      [] { KMeans({.num_clusters = 2, .branching = 1}); }));

  // Wider than kMaxDims: not supported, even with an explicit list count.
  const std::vector<std::float32_t> wide(2 * 4091, 0.5F32);
  const Corpus wide_table = Corpus::CreateTemp(4091, wide);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)KMeans({.num_clusters = 1}).fit(wide_table); }));

  const auto table_values = UniformTable(4, 10);

  const Corpus table = Corpus::CreateTemp(4, table_values);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)KMeans({.num_clusters = 11}).fit(table); }));
}

void TestDefaultNumLists() {
  using caracal::common::pir::kPirPolyDegree;
  using caracal::server::index::DefaultNumLists;
  CHECK(DefaultNumLists(1'000'000, 128) == 33'334);
  CHECK(DefaultNumLists(100'000, 128) == 3'334);
  CHECK(DefaultNumLists(10'000'000, 96) == 250'000);
  CHECK(DefaultNumLists(100, 96) == 3);
  CHECK(DefaultNumLists(1, 128) == 1);
  CHECK(DefaultNumLists(0, 128) == 1);
  CHECK(DefaultNumLists(10'000'000, 96) <
        (kPirPolyDegree - 1) * (kPirPolyDegree - 1));
  CHECK(
      Throws<std::invalid_argument>([] { (void)DefaultNumLists(100, 4091); }));
}

// The proof-of-concept size with the default list count: 100,000 x 128,
// M = 3,334 lists of 29 or 30 (one PIR plaintext each).
void TestHundredThousandVectors() {
  const auto table_values = UniformTable(128, 100'000);
  const Corpus table = Corpus::CreateTemp(128, table_values);
  const auto start = std::chrono::steady_clock::now();
  const auto clusters = KMeans({.max_iterations = 10}).fit(table);
  const auto seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  CheckPartition(clusters, table, 3'334);

  std::size_t smallest = table.size();
  std::size_t largest = 0;
  for (const Cluster& cluster : clusters) {
    smallest = std::min(smallest, cluster.size());
    largest = std::max(largest, cluster.size());
  }
  std::printf(
      "100k x 128, M=3334, 10 iterations: %.2f s, cluster sizes %zu..%zu\n",
      seconds, smallest, largest);
}

}  // namespace

int main() {
  TestDefaultNumLists();
  TestRecoversSeparatedBlobs();
  TestPartitionOnRandomData();
  TestOneClusterPerVector();
  TestDeterministicPerSeed();
  TestRejectsBadOptions();
  TestHundredThousandVectors();
  std::puts("kmeans_test: all checks passed");
  return 0;
}
