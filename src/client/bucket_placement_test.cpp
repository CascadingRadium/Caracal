#include "src/client/bucket_placement.hpp"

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

namespace {

#undef CHECK  // psi's headers bring yacl's
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::client::kNoLabel;
using caracal::client::PlaceLabels;
using caracal::common::pir::BucketLayout;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// For random selections of `count` labels: each label lands in exactly one
// bucket, a bucket that lists it (so the server's bucket holds it), and
// every other bucket is empty.
void CheckPlacements(const BucketLayout& layout, std::size_t count,
                     std::size_t trials) {
  std::mt19937_64 rng(count);
  std::vector<std::uint32_t> all(layout.num_labels());
  std::iota(all.begin(), all.end(), 0U);
  for (std::size_t t = 0; t < trials; ++t) {
    std::ranges::shuffle(all, rng);
    const std::vector<std::uint32_t> labels(all.begin(), all.begin() + count);
    const std::vector<std::uint32_t> placed = PlaceLabels(layout, labels);
    CHECK(placed.size() == layout.num_buckets());
    for (const std::uint32_t label : labels) {
      CHECK(std::ranges::count(placed, label) == 1);
    }
    CHECK(static_cast<std::size_t>(std::ranges::count(placed, kNoLabel)) ==
          layout.num_buckets() - count);
    for (std::size_t b = 0; b < placed.size(); ++b) {
      if (placed[b] != kNoLabel) {
        CHECK(std::ranges::binary_search(layout.bucket(b), placed[b]));
      }
    }
  }
}

void TestSiftShape() { CheckPlacements(BucketLayout(33'334, 32), 32, 200); }

void TestSmallShape() {
  const BucketLayout layout(20, 4);
  CheckPlacements(layout, 4, 500);
  CheckPlacements(layout, 1, 50);  // fewer labels than the batch size
  CHECK(std::ranges::count(PlaceLabels(layout, {}), kNoLabel) == 12);
}

void TestRejectsBadLabels() {
  const BucketLayout layout(20, 4);
  CHECK(Throws<std::invalid_argument>([&] {
    (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 2, 3, 4, 5});
  }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)PlaceLabels(layout, std::vector<std::uint32_t>{1, 2, 1}); }));
  CHECK(Throws<std::out_of_range>(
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
