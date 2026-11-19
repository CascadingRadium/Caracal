#include "src/server/snapshot/shuffle.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/list_buckets.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::common::util::AesCtrRng;
using caracal::server::index::ListBuckets;
using caracal::server::snapshot::ShuffleWithinBuckets;

std::vector<std::size_t> RealBucketOfFake(
    const ListBuckets& buckets, const std::vector<std::uint32_t>& to_real) {
  const auto& layout = buckets.layout();
  EXPECT(to_real.size() == layout.num_lists());
  std::vector<bool> seen(to_real.size(), false);
  for (const std::uint32_t real : to_real) {
    EXPECT(real < seen.size() && !seen[real]);
    seen[real] = true;
  }
  std::vector<std::size_t> real_of(layout.num_buckets());
  std::set<std::size_t> used;
  for (std::size_t f = 0; f < layout.num_buckets(); ++f) {
    real_of[f] = buckets.bucket_of()[to_real[layout.label(f, 0)]];
    for (std::size_t c = 0; c < layout.bucket_size(f); ++c) {
      EXPECT(buckets.bucket_of()[to_real[layout.label(f, c)]] == real_of[f]);
    }
    EXPECT(layout.bucket_size(real_of[f]) == layout.bucket_size(f));
    EXPECT(used.insert(real_of[f]).second);
  }
  return real_of;
}

void TestKeepsBucketsTogether() {
  const ListBuckets buckets(3, {2, 0, 1, 0, 1, 2, 0, 0, 1, 2});
  AesCtrRng rng;
  for (int trial = 0; trial < 200; ++trial) {
    const auto real_of =
        RealBucketOfFake(buckets, ShuffleWithinBuckets(buckets, rng));
    EXPECT(real_of[0] == 0);
  }
}

void TestBucketsAndCellsAreReshuffled() {
  const ListBuckets buckets(3, {2, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2});
  AesCtrRng rng;
  constexpr int kTrials = 3000;
  std::map<std::pair<std::size_t, std::size_t>, int> bucket_hits;
  std::map<std::pair<std::uint32_t, std::uint32_t>, int> cell_hits;
  for (int trial = 0; trial < kTrials; ++trial) {
    const std::vector<std::uint32_t> to_real =
        ShuffleWithinBuckets(buckets, rng);
    const auto real_of = RealBucketOfFake(buckets, to_real);
    for (std::size_t f = 0; f < real_of.size(); ++f) {
      ++bucket_hits[{f, real_of[f]}];
    }
    for (std::uint32_t label = 0; label < to_real.size(); ++label) {
      ++cell_hits[{label, to_real[label]}];
    }
  }
  EXPECT(bucket_hits.size() == 9);
  for (const auto& [pair, hits] : bucket_hits) {
    EXPECT(hits > kTrials / 3 - 200 && hits < kTrials / 3 + 200);
  }
  EXPECT(cell_hits.size() == 12 * 12);
  for (const auto& [pair, hits] : cell_hits) {
    EXPECT(hits > kTrials / 12 - 120 && hits < kTrials / 12 + 120);
  }
}

void TestOneBucket() {
  const ListBuckets buckets(1, {0, 0, 0, 0});
  AesCtrRng rng;
  std::set<std::vector<std::uint32_t>> orders;
  for (int trial = 0; trial < 200; ++trial) {
    const auto to_real = ShuffleWithinBuckets(buckets, rng);
    (void)RealBucketOfFake(buckets, to_real);
    orders.insert(to_real);
  }
  EXPECT(orders.size() == 24);
}

}  // namespace

int main() {
  TestKeepsBucketsTogether();
  TestBucketsAndCellsAreReshuffled();
  TestOneBucket();
  return 0;
}
