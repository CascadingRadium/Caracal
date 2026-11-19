#include "src/client/pir/bucket_placement.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::client::pir::kNoLabel;
using caracal::client::pir::PlaceLabels;
using caracal::common::pir::BucketLayout;
using caracal::testing::Throws;

std::vector<std::uint32_t> Expected(const BucketLayout& layout,
                                    const std::vector<std::uint32_t>& ranked) {
  std::vector<std::uint32_t> placed(layout.num_buckets(), kNoLabel);
  for (const std::uint32_t label : ranked) {
    std::uint32_t& slot = placed[label % layout.num_buckets()];
    if (slot == kNoLabel) {
      slot = label;
    }
  }
  return placed;
}

void TestKeepsTheBestLabelPerBucket() {
  const BucketLayout layout(9, 3);
  const std::vector<std::uint32_t> placed =
      PlaceLabels(layout, std::vector<std::uint32_t>{1, 2, 4});
  EXPECT(placed == (std::vector<std::uint32_t>{kNoLabel, 1, 2}));
  EXPECT(PlaceLabels(layout, std::vector<std::uint32_t>{4, 2, 1}) ==
         (std::vector<std::uint32_t>{kNoLabel, 4, 2}));
  EXPECT(PlaceLabels(layout, std::vector<std::uint32_t>{8, 5, 6, 0}) ==
         (std::vector<std::uint32_t>{6, kNoLabel, 8}));
}

void TestEmptySelection() {
  const BucketLayout layout(20, 4);
  EXPECT(PlaceLabels(layout, {}) == std::vector<std::uint32_t>(4, kNoLabel));
}

void TestRandomRankings() {
  const BucketLayout layout(33'334, 183);
  std::mt19937_64 rng(5);
  std::vector<std::uint32_t> all(layout.num_lists());
  std::iota(all.begin(), all.end(), 0U);
  for (const std::size_t count : {1UL, 50UL, 183UL, 400UL}) {
    for (int trial = 0; trial < 20; ++trial) {
      std::ranges::shuffle(all, rng);
      const std::vector<std::uint32_t> ranked(all.begin(), all.begin() + count);
      const std::vector<std::uint32_t> placed = PlaceLabels(layout, ranked);
      EXPECT(placed == Expected(layout, ranked));
      for (std::size_t b = 0; b < placed.size(); ++b) {
        if (placed[b] != kNoLabel) {
          EXPECT(layout.bucket_of(placed[b]) == b);
        }
      }
    }
  }
}

void TestRejectsBadLabels() {
  const BucketLayout layout(20, 4);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 2, 1}); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 5, 1}); }));
  EXPECT(Throws<std::out_of_range>(
      [&] { (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 20}); }));
}

}  // namespace

int main() {
  TestKeepsTheBestLabelPerBucket();
  TestEmptySelection();
  TestRandomRankings();
  TestRejectsBadLabels();
  return 0;
}
