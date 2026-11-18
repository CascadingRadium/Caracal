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

// Each bucket holds the first (nearest) label that hashes to it, or kNoLabel.
void CheckNearestWins(const BucketLayout& layout,
                      const std::vector<std::uint32_t>& labels) {
  const std::vector<std::uint32_t> placed = PlaceLabels(layout, labels);
  EXPECT(placed.size() == layout.num_buckets());
  for (std::size_t b = 0; b < placed.size(); ++b) {
    const auto first = std::ranges::find_if(labels, [&](std::uint32_t label) {
      return layout.bucket_of(label) == b;
    });
    EXPECT(placed[b] == (first == labels.end() ? kNoLabel : *first));
  }
  if (!labels.empty()) {
    EXPECT(std::ranges::count(placed, labels[0]) == 1);  // never dropped
  }
}

void TestNearestWins() {
  std::mt19937_64 rng(7);
  for (const std::size_t batch : {1UL, 3UL, 6UL, 10UL}) {
    const BucketLayout layout(40, batch);
    std::vector<std::uint32_t> all(layout.num_labels());
    std::iota(all.begin(), all.end(), 0U);
    for (std::size_t t = 0; t < 300; ++t) {
      std::ranges::shuffle(all, rng);
      CheckNearestWins(
          layout, std::vector<std::uint32_t>(all.begin(), all.begin() + batch));
    }
  }
  const BucketLayout sift(33'334, 183);
  std::vector<std::uint32_t> all(sift.num_labels());
  std::iota(all.begin(), all.end(), 0U);
  std::size_t kept = 0;
  for (std::size_t t = 0; t < 50; ++t) {
    std::ranges::shuffle(all, rng);
    const std::vector<std::uint32_t> labels(all.begin(), all.begin() + 183);
    CheckNearestWins(sift, labels);
    kept += 183 - std::ranges::count(PlaceLabels(sift, labels), kNoLabel);
  }
  std::printf("SIFT shape: %.1f%% of labels kept\n",
              100.0 * static_cast<double>(kept) / (50.0 * 183));
  EXPECT(std::ranges::count(PlaceLabels(sift, {}), kNoLabel) == 183);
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
  TestNearestWins();
  TestRejectsBadLabels();
  std::puts("bucket_placement_test: all checks passed");
  return 0;
}
