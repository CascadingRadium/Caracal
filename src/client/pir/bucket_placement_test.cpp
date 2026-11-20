#include "src/client/pir/bucket_placement.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/common/pir/cuckoo_layout.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::client::pir::CellOf;
using caracal::client::pir::kNoLabel;
using caracal::client::pir::PlaceLabels;
using caracal::common::pir::BucketLayout;
using caracal::common::pir::CuckooLayout;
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

void TestCellOfOneBucket() {
  const BucketLayout layout(10, 3);
  for (std::uint32_t label = 0; label < 10; ++label) {
    EXPECT(CellOf(layout, layout.bucket_of(label), label) ==
           layout.cell_of(label));
  }
  EXPECT(Throws<std::invalid_argument>([&] { (void)CellOf(layout, 0, 1); }));
}

void CheckCuckooPlacements(const CuckooLayout& layout, std::size_t count,
                           std::size_t trials) {
  std::mt19937_64 rng(count);
  std::vector<std::uint32_t> all(layout.num_labels());
  std::iota(all.begin(), all.end(), 0U);
  for (std::size_t t = 0; t < trials; ++t) {
    std::ranges::shuffle(all, rng);
    const std::vector<std::uint32_t> labels(all.begin(), all.begin() + count);
    const std::vector<std::uint32_t> placed = PlaceLabels(layout, labels);
    EXPECT(placed.size() == layout.num_buckets());
    for (const std::uint32_t label : labels) {
      EXPECT(std::ranges::count(placed, label) == 1);
    }
    EXPECT(static_cast<std::size_t>(std::ranges::count(placed, kNoLabel)) ==
           layout.num_buckets() - count);
    for (std::size_t b = 0; b < placed.size(); ++b) {
      if (placed[b] != kNoLabel) {
        EXPECT(std::ranges::binary_search(layout.bucket(b), placed[b]));
        EXPECT(layout.bucket(b)[CellOf(layout, b, placed[b])] == placed[b]);
      }
    }
  }
}

void TestCuckooSiftShape() {
  CheckCuckooPlacements(CuckooLayout(33'334, 32), 32, 200);
}

void TestCuckooSmallShape() {
  const CuckooLayout layout(20, 4);
  CheckCuckooPlacements(layout, 4, 500);
  CheckCuckooPlacements(layout, 1, 50);
  EXPECT(std::ranges::count(PlaceLabels(layout, {}), kNoLabel) == 12);
}

void TestCuckooRejectsBadLabels() {
  const CuckooLayout layout(20, 4);
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 2, 3, 4, 5});
  }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 2, 1}); }));
  EXPECT(Throws<std::out_of_range>(
      [&] { (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 20}); }));
}

}  // namespace

int main() {
  TestKeepsTheBestLabelPerBucket();
  TestEmptySelection();
  TestRandomRankings();
  TestRejectsBadLabels();
  TestCellOfOneBucket();
  TestCuckooSiftShape();
  TestCuckooSmallShape();
  TestCuckooRejectsBadLabels();
  return 0;
}
