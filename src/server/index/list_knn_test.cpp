#include "src/server/index/list_knn.hpp"

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::server::index::Cluster;
using caracal::server::index::ListNeighbor;
using caracal::server::index::NearestLists;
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

std::vector<std::uint32_t> Ids(const std::vector<ListNeighbor>& table) {
  std::vector<std::uint32_t> ids;
  for (const ListNeighbor& cell : table) {
    ids.push_back(cell.list);
  }
  return ids;
}

void TestToyTable() {
  const std::vector<ListNeighbor> table = NearestLists(Toy(), 4);
  const std::vector<std::uint32_t> want = {
      0, 5, 2, 1,  1, 7,  5, 10, 2,  6,  0, 3, 3,  6, 4, 2,
      4, 8, 3, 9,  5, 0,  1, 2,  6,  2,  3, 0, 7,  10, 1, 11,
      8, 9, 4, 0,  9, 8,  4, 5,  10, 7, 11, 1, 11, 10, 7, 1};
  EXPECT(Ids(table) == want);
  for (std::size_t i = 0; i < 12; ++i) {
    EXPECT(table[i * 4].squared_distance == 0.0F32);
    for (std::size_t r = 1; r < 4; ++r) {
      EXPECT(table[i * 4 + r - 1].squared_distance <=
             table[i * 4 + r].squared_distance);
    }
  }
}

void TestTiesBreakByListId() {
  const std::vector<ListNeighbor> table =
      NearestLists(Points({{0.0F}, {1.0F}, {1.0F}, {-1.0F}}), 4);
  EXPECT(Ids(table) == (std::vector<std::uint32_t>{0, 1, 2, 3,  1, 2, 0, 3,
                                                    2, 1, 0, 3,  3, 0, 1, 2}));
}

void TestOneColumnIsItself() {
  const std::vector<ListNeighbor> table = NearestLists(Toy(), 1);
  EXPECT(table.size() == 12);
  for (std::size_t i = 0; i < 12; ++i) {
    EXPECT(table[i].list == i);
  }
}

void TestSameAtAnyThreadCount() {
  const std::vector<Cluster> clusters = Random(300, 8, 5);
  omp_set_num_threads(1);
  const std::vector<ListNeighbor> one = NearestLists(clusters, 17);
  omp_set_num_threads(16);
  const std::vector<ListNeighbor> many = NearestLists(clusters, 17);
  EXPECT(std::ranges::equal(one, many, [](const auto& a, const auto& b) {
    return a.list == b.list && a.squared_distance == b.squared_distance;
  }));
}

void TestRejects() {
  const std::vector<Cluster> clusters = Toy();
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)NearestLists(clusters, 0); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)NearestLists(clusters, 13); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)NearestLists(std::vector<Cluster>{}, 1); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)NearestLists(Points({{0.0F, 1.0F}, {2.0F}}), 1); }));
}

}  // namespace

int main() {
  TestToyTable();
  TestTiesBreakByListId();
  TestOneColumnIsItself();
  TestSameAtAnyThreadCount();
  TestRejects();
  return 0;
}
