#include "src/client/pir/bucket_placement.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::client::pir::kNoLabel;
using caracal::client::pir::PlaceLabels;
using caracal::common::pir::BucketLayout;

void CheckPlacements(const BucketLayout& layout, std::size_t count,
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
      }
    }
  }
}

void TestSiftShape() { CheckPlacements(BucketLayout(33'334, 32), 32, 200); }

void TestSmallShape() {
  const BucketLayout layout(20, 4);
  CheckPlacements(layout, 4, 500);
  CheckPlacements(layout, 1, 50);
  EXPECT(std::ranges::count(PlaceLabels(layout, {}), kNoLabel) == 12);
}

void TestRejectsBadLabels() {
  const BucketLayout layout(20, 4);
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
  TestSiftShape();
  TestSmallShape();
  TestRejectsBadLabels();
  std::puts("bucket_placement_test: all checks passed");
  return 0;
}
