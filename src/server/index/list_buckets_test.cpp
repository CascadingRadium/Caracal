#include "src/server/index/list_buckets.hpp"

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <stdfloat>
#include <utility>
#include <vector>

#include "src/common/pir/cuckoo_layout.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/list_knn.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::common::pir::CuckooNumBuckets;
using caracal::server::index::AssignBuckets;
using caracal::server::index::Cluster;
using caracal::server::index::DefaultNprobe;
using caracal::server::index::DefaultNumBuckets;
using caracal::server::index::ListBuckets;
using caracal::server::index::ListNeighbor;
using caracal::server::index::NearestLists;
using caracal::server::index::NumBucketsFor;
using caracal::testing::Throws;

std::vector<Cluster> Points(const std::vector<std::vector<float>>& points) {
  std::vector<Cluster> clusters;
  for (const std::vector<float>& point : points) {
    clusters.emplace_back(
        std::vector<std::float32_t>(point.begin(), point.end()),
        std::vector<std::uint32_t>{});
  }
  return clusters;
}

std::vector<Cluster> Toy() {
  return Points({{0.0F, 0.0F},
                 {1.77F, -1.23F},
                 {-0.36F, 1.35F},
                 {-1.96F, 2.92F},
                 {-3.42F, 1.29F},
                 {-0.01F, -0.92F},
                 {-0.37F, 2.3F},
                 {2.27F, -2.32F},
                 {-3.17F, -0.24F},
                 {-2.63F, -0.8F},
                 {2.87F, -2.72F},
                 {3.68F, -2.61F}});
}

std::vector<Cluster> Random(std::size_t n, std::size_t dims,
                            std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> value(0.0F, 1.0F);
  std::vector<std::vector<float>> points(n, std::vector<float>(dims));
  for (std::vector<float>& point : points) {
    for (float& x : point) {
      x = value(rng);
    }
  }
  return Points(points);
}

std::size_t ClashingRows(const std::vector<Cluster>& clusters,
                         const ListBuckets& buckets) {
  const std::size_t m = buckets.layout().num_buckets();
  const std::vector<ListNeighbor> table = NearestLists(clusters, m);
  std::size_t clashing = 0;
  for (std::size_t i = 0; i < clusters.size(); ++i) {
    std::set<std::uint32_t> used;
    for (std::size_t r = 0; r < m; ++r) {
      used.insert(buckets.bucket_of()[table[i * m + r].list]);
    }
    clashing += used.size() < m ? 1 : 0;
  }
  return clashing;
}

std::vector<Cluster> Blobs(std::size_t num_blobs, std::size_t per_blob,
                           std::size_t dims, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> noise(0.0F, 0.01F);
  std::vector<std::size_t> order(num_blobs * per_blob);
  for (std::size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::ranges::shuffle(order, rng);
  std::vector<Cluster> clusters;
  for (const std::size_t i : order) {
    const std::size_t blob = i / per_blob;
    std::vector<std::float32_t> centroid(dims);
    for (std::size_t j = 0; j < dims; ++j) {
      const float center =
          j == blob % dims ? 10.0F * static_cast<float>(1 + blob / dims) : 0.0F;
      centroid[j] = static_cast<std::float32_t>(center + noise(rng));
    }
    clusters.emplace_back(std::move(centroid), std::vector<std::uint32_t>{});
  }
  return clusters;
}

std::size_t BlobOf(const Cluster& cluster, std::size_t dims) {
  for (std::size_t j = 0; j < dims; ++j) {
    const auto value = static_cast<float>(cluster.centroid()[j]);
    if (value > 5.0F) {
      return j + dims * (static_cast<std::size_t>(value / 10.0F + 0.5F) - 1);
    }
  }
  return dims * 1000;
}

void CheckMatchesLayout(const ListBuckets& buckets) {
  const auto& layout = buckets.layout();
  std::vector<int> seen(layout.num_lists(), 0);
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    const auto lists = buckets.lists(b);
    EXPECT(lists.size() == layout.bucket_size(b));
    EXPECT(std::ranges::is_sorted(lists));
    for (const std::uint32_t list : lists) {
      EXPECT(buckets.bucket_of()[list] == b);
      ++seen[list];
    }
  }
  for (const int count : seen) {
    EXPECT(count == 1);
  }
}

void TestDefaultNprobe() {
  EXPECT(DefaultNprobe(1) == 1);
  EXPECT(DefaultNprobe(2) == 1);
  EXPECT(DefaultNprobe(3) == 2);
  EXPECT(DefaultNprobe(16) == 4);
  EXPECT(DefaultNprobe(20) == 4);
  EXPECT(DefaultNprobe(3'334) == 58);
  EXPECT(DefaultNprobe(33'334) == 183);
}

void TestDefaultNumBuckets() {
  EXPECT(DefaultNumBuckets(1) == 1);
  EXPECT(DefaultNumBuckets(2) == 2);
  EXPECT(DefaultNumBuckets(3) == 3);
  EXPECT(DefaultNumBuckets(16) == 12);
  EXPECT(DefaultNumBuckets(20) == 12);
  EXPECT(DefaultNumBuckets(3'334) == 80);
  EXPECT(DefaultNumBuckets(25'000) == 207);
  EXPECT(DefaultNumBuckets(33'334) == 239);
  EXPECT(NumBucketsFor(33'334, 183) == 239);
  EXPECT(NumBucketsFor(33'334, 150) == 197);
  EXPECT(NumBucketsFor(33'334, 120) == 159);
  EXPECT(NumBucketsFor(25'000, 130) == 172);
  EXPECT(NumBucketsFor(25'000, 105) == 140);
  EXPECT(NumBucketsFor(20, 1'000) == 20);
  EXPECT(NumBucketsFor(20, 0) == CuckooNumBuckets(1));
  for (const std::size_t n : {20, 3'334, 25'000, 33'334}) {
    EXPECT(DefaultNumBuckets(n) == CuckooNumBuckets(DefaultNprobe(n)));
  }
  for (std::size_t n = 1; n < 2000; ++n) {
    EXPECT(DefaultNumBuckets(n) >= 1 && DefaultNumBuckets(n) <= n);
  }
}

void TestListBuckets() {
  const ListBuckets buckets(3, {2, 0, 1, 0, 1, 2, 0, 0, 1, 2});
  EXPECT(buckets.layout().num_lists() == 10);
  EXPECT(buckets.layout().num_buckets() == 3);
  EXPECT(std::ranges::equal(buckets.lists(0),
                            std::vector<std::uint32_t>{1, 3, 6, 7}));
  EXPECT(std::ranges::equal(buckets.lists(1),
                            std::vector<std::uint32_t>{2, 4, 8}));
  EXPECT(std::ranges::equal(buckets.lists(2),
                            std::vector<std::uint32_t>{0, 5, 9}));
  CheckMatchesLayout(buckets);
  EXPECT(Throws<std::out_of_range>([&] { (void)buckets.lists(3); }));
}

void TestListBucketsRejects() {
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)ListBuckets(3, {0, 1, 2, 0, 1, 2, 0, 1, 2, 2}); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)ListBuckets(3, {0, 1, 3, 0, 1, 2, 0, 1, 2, 0}); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)ListBuckets(0, {0}); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)ListBuckets(3, {0, 1}); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)ListBuckets(1, {}); }));
}

void TestGroupsLandInDistinctBuckets() {
  constexpr std::size_t kBlobs = 6;
  constexpr std::size_t kPerBlob = 7;
  constexpr std::size_t kDims = 8;
  const std::vector<Cluster> clusters = Blobs(kBlobs, kPerBlob, kDims, 3);
  const ListBuckets buckets = AssignBuckets(clusters, {.num_buckets = 7});
  CheckMatchesLayout(buckets);
  std::vector<std::set<std::uint32_t>> used(kBlobs);
  for (std::size_t list = 0; list < clusters.size(); ++list) {
    const std::size_t blob = BlobOf(clusters[list], kDims);
    EXPECT(blob < kBlobs);
    EXPECT(used[blob].insert(buckets.bucket_of()[list]).second);
  }
}

void TestUnevenSizes() {
  const std::vector<Cluster> clusters = Blobs(5, 9, 4, 11);
  for (const std::size_t b : {1UL, 2UL, 4UL, 7UL, 10UL, 44UL, 45UL}) {
    CheckMatchesLayout(AssignBuckets(clusters, {.num_buckets = b}));
  }
  const ListBuckets by_default = AssignBuckets(clusters);
  EXPECT(by_default.layout().num_buckets() == DefaultNumBuckets(45));
  CheckMatchesLayout(by_default);
  const ListBuckets for_nprobe = AssignBuckets(clusters, {.nprobe = 3});
  EXPECT(for_nprobe.layout().num_buckets() == NumBucketsFor(45, 3));
  CheckMatchesLayout(for_nprobe);
}

void TestToyHasAtMostTwoClashes() {
  const std::vector<Cluster> clusters = Toy();
  const ListBuckets buckets = AssignBuckets(clusters, {.num_buckets = 4});
  CheckMatchesLayout(buckets);
  EXPECT(ClashingRows(clusters, buckets) <= 2);
}

void TestRandomInputsFillTheLayout() {
  std::uint64_t seed = 1;
  for (const auto& [n, b] : {std::pair<std::size_t, std::size_t>{50, 7},
                             {97, 10},
                             {200, 14},
                             {31, 31},
                             {31, 1}}) {
    CheckMatchesLayout(AssignBuckets(Random(n, 5, seed++), {.num_buckets = b}));
  }
}

void TestSameAtAnyThreadCount() {
  const std::vector<Cluster> clusters = Random(400, 6, 9);
  omp_set_num_threads(1);
  const ListBuckets one = AssignBuckets(clusters);
  omp_set_num_threads(16);
  const ListBuckets many = AssignBuckets(clusters);
  EXPECT(std::ranges::equal(one.bucket_of(), many.bucket_of()));
}

void TestAssignRejects() {
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)AssignBuckets(std::vector<Cluster>{}); }));
  const std::vector<Cluster> clusters = Blobs(2, 3, 4, 1);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)AssignBuckets(clusters, {.num_buckets = 0}); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)AssignBuckets(clusters, {.num_buckets = 7}); }));
  std::vector<Cluster> mixed = Blobs(2, 3, 4, 1);
  mixed.emplace_back(std::vector<std::float32_t>(5, 0.0F32),
                     std::vector<std::uint32_t>{});
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)AssignBuckets(mixed, {.num_buckets = 2}); }));
}

}  // namespace

int main() {
  TestDefaultNprobe();
  TestDefaultNumBuckets();
  TestListBuckets();
  TestListBucketsRejects();
  TestGroupsLandInDistinctBuckets();
  TestUnevenSizes();
  TestToyHasAtMostTwoClashes();
  TestRandomInputsFillTheLayout();
  TestSameAtAnyThreadCount();
  TestAssignRejects();
  return 0;
}
