#include "src/algo/capped_clusters.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "src/algo/kmeans.hpp"
#include "src/index/corpus.hpp"
#include "src/utils/distance.hpp"
#include "src/utils/random.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using namespace caracal;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// Every point in exactly one chunk, no chunk above the cap or empty,
// centroids are member means, and the count lands near the target.
void TestCapPartitionAndCount() {
  const auto table_values = utils::UniformTable(16, 5000);
  const index::Corpus table = index::Corpus::CreateTemp(16, table_values);
  const auto coarse = algo::KMeans({.num_clusters = 10}).fit(table);
  const auto chunks = algo::SplitCapped(
      coarse, table, {.max_points = 20, .target_clusters = 440});

  std::vector<int> seen(table.size(), 0);
  std::size_t largest = 0;
  for (const index::Cluster& c : chunks) {
    CHECK(!c.empty() && c.size() <= 20);
    largest = std::max(largest, c.size());
    CHECK(std::ranges::is_sorted(c.members()));
    std::vector<double> mean(16, 0.0);
    for (const auto id : c.members()) {
      ++seen[id];
      for (std::size_t k = 0; k < 16; ++k) mean[k] += table.vector(id)[k];
    }
    for (std::size_t k = 0; k < 16; ++k) {
      const double m = mean[k] / static_cast<double>(c.size());
      CHECK(std::abs(m - static_cast<double>(c.centroid()[k])) < 1e-4);
    }
  }
  CHECK(std::ranges::all_of(seen, [](int v) { return v == 1; }));
  CHECK(largest == 20);
  // Proportional rounding moves the total a little off the target.
  CHECK(chunks.size() >= 420 && chunks.size() <= 460);
}

// Chunks are local: each point sits in a chunk whose centroid is near it,
// much nearer on average than a random chunk.
void TestChunksAreCompact() {
  const auto table_values = utils::UniformTable(8, 3000, 7);
  const index::Corpus table = index::Corpus::CreateTemp(8, table_values);
  const auto coarse = algo::KMeans({.num_clusters = 5}).fit(table);
  const auto chunks = algo::SplitCapped(coarse, table, {.max_points = 20});
  CHECK(chunks.size() >= 150);  // at least 3000 / 20
  double own = 0.0;
  double other = 0.0;
  for (std::size_t c = 0; c < chunks.size(); ++c) {
    const auto& far = chunks[(c + chunks.size() / 2) % chunks.size()];
    for (const auto id : chunks[c].members()) {
      own += utils::L2Squared(table.vector(id), chunks[c].centroid());
      other += utils::L2Squared(table.vector(id), far.centroid());
    }
  }
  CHECK(own < 0.5 * other);
}

void TestRejectsBadInput() {
  const auto table_values = utils::UniformTable(4, 100);
  const index::Corpus table = index::Corpus::CreateTemp(4, table_values);
  const auto coarse = algo::KMeans({.num_clusters = 2}).fit(table);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)algo::SplitCapped(coarse, table, {.max_points = 0}); }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)algo::SplitCapped(coarse, table, {.iterations = 0}); }));
  const std::vector<index::Cluster> bad = {
      index::Cluster(std::vector<std::float32_t>(4, 0.0F32), {100})};
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)algo::SplitCapped(bad, table, {}); }));
}

}  // namespace

int main() {
  TestCapPartitionAndCount();
  TestChunksAreCompact();
  TestRejectsBadInput();
  std::puts("capped_clusters_test: all checks passed");
  return 0;
}
