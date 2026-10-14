#include "src/server/offline/capped_clusters.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "src/common/util/distance.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/offline/kmeans.hpp"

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
  const auto table_values = common::util::UniformTable(16, 5000);
  const server::index::Corpus table =
      server::index::Corpus::CreateTemp(16, table_values);
  const auto coarse = server::offline::KMeans({.num_clusters = 10}).fit(table);
  const auto chunks = server::offline::SplitCapped(
      coarse, table, {.max_points = 20, .target_clusters = 440});

  std::vector<int> seen(table.size(), 0);
  std::size_t largest = 0;
  for (const server::index::Cluster& c : chunks) {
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
  const auto table_values = common::util::UniformTable(8, 3000, 7);
  const server::index::Corpus table =
      server::index::Corpus::CreateTemp(8, table_values);
  const auto coarse = server::offline::KMeans({.num_clusters = 5}).fit(table);
  const auto chunks =
      server::offline::SplitCapped(coarse, table, {.max_points = 20});
  CHECK(chunks.size() >= 150);  // at least 3000 / 20
  double own = 0.0;
  double other = 0.0;
  for (std::size_t c = 0; c < chunks.size(); ++c) {
    const auto& far = chunks[(c + chunks.size() / 2) % chunks.size()];
    for (const auto id : chunks[c].members()) {
      own += common::util::L2Squared(table.vector(id), chunks[c].centroid());
      other += common::util::L2Squared(table.vector(id), far.centroid());
    }
  }
  CHECK(own < 0.5 * other);
}

void TestRejectsBadInput() {
  const auto table_values = common::util::UniformTable(4, 100);
  const server::index::Corpus table =
      server::index::Corpus::CreateTemp(4, table_values);
  const auto coarse = server::offline::KMeans({.num_clusters = 2}).fit(table);
  CHECK(Throws<std::invalid_argument>([&] {
    (void)server::offline::SplitCapped(coarse, table, {.max_points = 0});
  }));
  CHECK(Throws<std::invalid_argument>([&] {
    (void)server::offline::SplitCapped(coarse, table, {.iterations = 0});
  }));
  const std::vector<server::index::Cluster> bad = {
      server::index::Cluster(std::vector<std::float32_t>(4, 0.0F32), {100})};
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)server::offline::SplitCapped(bad, table, {}); }));
}

}  // namespace

int main() {
  TestCapPartitionAndCount();
  TestChunksAreCompact();
  TestRejectsBadInput();
  std::puts("capped_clusters_test: all checks passed");
  return 0;
}
