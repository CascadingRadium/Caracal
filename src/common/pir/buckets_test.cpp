#include "src/common/pir/buckets.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::common::pir::BucketLayout;

void CheckLayout(const BucketLayout& layout) {
  const std::size_t buckets = layout.num_buckets();
  std::size_t largest = 0;
  for (std::size_t b = 0; b < buckets; ++b) {
    const auto labels = layout.bucket(b);
    EXPECT(std::ranges::adjacent_find(labels, std::ranges::greater_equal{}) ==
           labels.end());
    EXPECT(layout.padding_cell(b) == labels.size());
    for (std::size_t c = 0; c < labels.size(); ++c) {
      EXPECT(layout.cell(b, labels[c]) == c);
    }
    largest = std::max(largest, labels.size());
  }
  EXPECT(layout.capacity() == largest + 1);

  for (std::uint32_t s = 0; s < layout.num_labels(); ++s) {
    const unsigned __int128 code = layout.code(s);
    const std::size_t first = static_cast<std::uint64_t>(code) % buckets;
    const std::size_t second = static_cast<std::uint64_t>(code >> 64) % buckets;
    EXPECT(layout.candidates(s).size() == (first == second ? 1U : 2U));
    for (std::size_t b = 0; b < buckets; ++b) {
      EXPECT(std::ranges::binary_search(layout.bucket(b), s) ==
             (b == first || b == second));
    }
  }
}

void TestSiftShape() {
  const BucketLayout layout(33'334, 183);
  EXPECT(layout.num_labels() == 33'334);
  EXPECT(layout.batch_size() == 183);
  EXPECT(layout.num_buckets() == 183);  // one bucket per batch slot
  CheckLayout(layout);
  std::size_t stored = 0;
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    stored += layout.bucket(b).size();
  }
  EXPECT(stored <= 2 * 33'334 && stored > 2 * 33'334 * 99 / 100);
  std::printf("SIFT shape: %zu buckets, capacity %zu, %zu cells\n",
              layout.num_buckets(), layout.capacity(), stored);

  const BucketLayout again(33'334, 183);
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    EXPECT(std::ranges::equal(layout.bucket(b), again.bucket(b)));
  }
}

void TestSmallShape() {
  const BucketLayout layout(20, 4);
  EXPECT(layout.num_buckets() == 4);
  CheckLayout(layout);
}

void TestRejectsBadArguments() {
  EXPECT(Throws<std::invalid_argument>([] { BucketLayout bad(0, 1); }));
  EXPECT(Throws<std::invalid_argument>([] { BucketLayout bad(5, 0); }));
  EXPECT(Throws<std::invalid_argument>([] { BucketLayout bad(5, 6); }));
  const BucketLayout layout(20, 4);
  EXPECT(Throws<std::out_of_range>([&] { (void)layout.bucket(4); }));
  EXPECT(Throws<std::out_of_range>([&] { (void)layout.code(20); }));
  for (std::uint32_t s = 0; s < 20; ++s) {
    for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
      if (!std::ranges::binary_search(layout.bucket(b), s)) {
        EXPECT(Throws<std::out_of_range>([&] { (void)layout.cell(b, s); }));
      }
    }
  }
}

}  // namespace

int main() {
  TestSiftShape();
  TestSmallShape();
  TestRejectsBadArguments();
  std::puts("buckets_test: all checks passed");
  return 0;
}
