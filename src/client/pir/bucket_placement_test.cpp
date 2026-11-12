#include "src/client/pir/bucket_placement.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::client::pir::kNoLabel;
using caracal::client::pir::PlaceLabels;
using caracal::common::pir::BucketLayout;

// Brute force: the most labels from `labels` that get distinct buckets.
std::size_t MaxPlaced(const BucketLayout& layout,
                      std::span<const std::uint32_t> labels,
                      std::vector<bool>& used) {
  if (labels.empty()) {
    return 0;
  }
  std::size_t best = MaxPlaced(layout, labels.subspan(1), used);  // skip it
  for (const std::size_t b : layout.candidates(labels[0])) {
    if (!used[b]) {
      used[b] = true;
      best = std::max(best, 1 + MaxPlaced(layout, labels.subspan(1), used));
      used[b] = false;
    }
  }
  return best;
}

std::size_t MaxPlaced(const BucketLayout& layout,
                      std::span<const std::uint32_t> labels) {
  std::vector<bool> used(layout.num_buckets(), false);
  return MaxPlaced(layout, labels, used);
}

void CheckNearestFirst(const BucketLayout& layout,
                       const std::vector<std::uint32_t>& labels) {
  const std::vector<std::uint32_t> placed = PlaceLabels(layout, labels);
  EXPECT(placed.size() == layout.num_buckets());
  std::vector<std::uint32_t> kept;
  for (std::size_t b = 0; b < placed.size(); ++b) {
    if (placed[b] != kNoLabel) {
      EXPECT(std::ranges::count(layout.candidates(placed[b]), b) == 1);
      kept.push_back(placed[b]);
    }
  }
  std::ranges::sort(kept);
  EXPECT(std::ranges::adjacent_find(kept) == kept.end());
  if (labels.size() > 12) {
    return;  // too many for the brute force
  }
  EXPECT(kept.size() == MaxPlaced(layout, labels));
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (!std::ranges::binary_search(kept, labels[i])) {
      // A dropped label cannot fit together with every nearer label.
      const std::span<const std::uint32_t> nearer(labels.data(), i + 1);
      EXPECT(MaxPlaced(layout, nearer) == i);
      break;
    }
  }
}

void TestKeepsNearestMaximumSet() {
  std::mt19937_64 rng(7);
  for (const std::size_t batch : {1UL, 3UL, 6UL, 10UL}) {
    const BucketLayout layout(40, batch);
    std::vector<std::uint32_t> all(layout.num_labels());
    std::iota(all.begin(), all.end(), 0U);
    for (std::size_t t = 0; t < 300; ++t) {
      std::ranges::shuffle(all, rng);
      CheckNearestFirst(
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
    CheckNearestFirst(sift, labels);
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
  TestKeepsNearestMaximumSet();
  TestRejectsBadLabels();
  std::puts("bucket_placement_test: all checks passed");
  return 0;
}
