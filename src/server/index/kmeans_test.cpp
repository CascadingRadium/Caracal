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

#include "src/common/pir/pack_layout.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/testing/temp_corpus.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using caracal::testing::Throws;

using caracal::server::index::Cluster;
using caracal::server::index::Corpus;
using caracal::server::index::KMeans;

void CheckPartition(const std::vector<Cluster>& clusters, const Corpus& table,
                    std::size_t m) {
  EXPECT(clusters.size() == m);
  std::vector<int> seen(table.size(), 0);
  for (const Cluster& cluster : clusters) {
    EXPECT(cluster.size() > 0);
    EXPECT(cluster.dims() == table.dims());

    std::vector<double> mean(table.dims(), 0.0);
    std::uint32_t previous = 0;
    bool first = true;
    for (const std::uint32_t id : cluster.members()) {
      EXPECT(id < table.size());
      ++seen[id];
      EXPECT(first || id > previous);
      previous = id;
      first = false;
      const auto row = table.vector(id);
      for (std::size_t k = 0; k < table.dims(); ++k) {
        mean[k] += row[k];
      }
    }
    for (std::size_t k = 0; k < table.dims(); ++k) {
      mean[k] /= static_cast<double>(cluster.size());
      EXPECT(std::abs(mean[k] - cluster.centroid()[k]) < 1e-4);
    }
  }
  for (const int count : seen) {
    EXPECT(count == 1);
  }
  const std::size_t small = table.size() / m;
  for (const Cluster& cluster : clusters) {
    EXPECT(cluster.size() == small ||
           (table.size() % m != 0 && cluster.size() == small + 1));
  }
}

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
  const Corpus table = caracal::server::testing::TempCorpus(2, table_values);
  const auto clusters = KMeans({.num_clusters = 3}).fit(table);
  CheckPartition(clusters, table, 3);

  for (const Cluster& cluster : clusters) {
    EXPECT(cluster.size() == 50);
    const std::uint32_t first = cluster.members().front();
    EXPECT(first % 50 == 0);
    EXPECT(cluster.members().back() == first + 49);
  }
}

void TestPartitionOnRandomData() {
  const auto table_values = caracal::testing::UniformTable(16, 2000);
  const Corpus table = caracal::server::testing::TempCorpus(16, table_values);
  const auto clusters = KMeans({.num_clusters = 20}).fit(table);
  CheckPartition(clusters, table, 20);
}

void TestOneClusterPerVector() {
  const auto table_values = caracal::testing::UniformTable(4, 30);
  const Corpus table = caracal::server::testing::TempCorpus(4, table_values);
  const auto clusters = KMeans({.num_clusters = 30}).fit(table);
  CheckPartition(clusters, table, 30);
  for (const Cluster& cluster : clusters) {
    EXPECT(cluster.size() == 1);
  }
}

void TestDeterministicPerSeed() {
  const auto table_values = caracal::testing::UniformTable(8, 500);
  const Corpus table = caracal::server::testing::TempCorpus(8, table_values);
  const auto a = KMeans({.num_clusters = 10, .seed = 3}).fit(table);
  const auto b = KMeans({.num_clusters = 10, .seed = 3}).fit(table);
  EXPECT(a.size() == b.size());
  for (std::size_t j = 0; j < a.size(); ++j) {
    EXPECT(std::vector<std::uint32_t>(a[j].members().begin(),
                                      a[j].members().end()) ==
           std::vector<std::uint32_t>(b[j].members().begin(),
                                      b[j].members().end()));
  }
}

void TestRejectsBadOptions() {
  EXPECT(Throws<std::invalid_argument>([] { KMeans({.num_clusters = 0}); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { KMeans({.num_clusters = 2, .max_iterations = 0}); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { KMeans({.num_clusters = 2, .branching = 1}); }));

  const std::vector<std::float32_t> wide(2 * 4091, 0.5F32);
  const Corpus wide_table = caracal::server::testing::TempCorpus(4091, wide);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)KMeans({.num_clusters = 1}).fit(wide_table); }));

  const auto table_values = caracal::testing::UniformTable(4, 10);

  const Corpus table = caracal::server::testing::TempCorpus(4, table_values);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)KMeans({.num_clusters = 11}).fit(table); }));
}

void TestDefaultNumLists() {
  using caracal::common::pir::kPirPolyDegree;
  using caracal::server::index::DefaultNumLists;
  EXPECT(DefaultNumLists(1'000'000, 128) == 33'334);
  EXPECT(DefaultNumLists(100'000, 128) == 3'334);
  EXPECT(DefaultNumLists(10'000'000, 96) == 256'411);
  EXPECT(DefaultNumLists(100, 96) == 3);
  EXPECT(DefaultNumLists(1, 128) == 1);
  EXPECT(DefaultNumLists(0, 128) == 1);
  EXPECT(DefaultNumLists(10'000'000, 96) <
         (kPirPolyDegree - 1) * (kPirPolyDegree - 1));
  EXPECT(
      Throws<std::invalid_argument>([] { (void)DefaultNumLists(100, 4090); }));
}

void TestHundredThousandVectors() {
  const auto table_values = caracal::testing::UniformTable(128, 100'000);
  const Corpus table = caracal::server::testing::TempCorpus(128, table_values);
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
