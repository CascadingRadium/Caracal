#include "src/common/pir/cuckoo_layout.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "psi/utils/cuckoo_index.h"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::common::pir::CuckooLayout;
using caracal::common::pir::kBucketHashes;

void CheckLayout(const CuckooLayout& layout) {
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
    const psi::CuckooIndex::HashRoom room(layout.code(s));
    std::array<bool, 1024> picked{};
    EXPECT(buckets <= picked.size());
    for (std::size_t i = 0; i < kBucketHashes; ++i) {
      picked[room.GetHash(i) % buckets] = true;
    }
    for (std::size_t b = 0; b < buckets; ++b) {
      EXPECT(std::ranges::binary_search(layout.bucket(b), s) == picked[b]);
    }
  }
}

void TestSiftShape() {
  const CuckooLayout layout(33'334, 32);
  EXPECT(layout.num_labels() == 33'334);
  EXPECT(layout.batch_size() == 32);
  EXPECT(layout.num_buckets() == 48);
  EXPECT(layout.cuckoo_options().NumBins() == 48);
  CheckLayout(layout);
  std::printf("SIFT shape: %zu buckets, capacity %zu\n", layout.num_buckets(),
              layout.capacity());

  const CuckooLayout again(33'334, 32);
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    EXPECT(std::ranges::equal(layout.bucket(b), again.bucket(b)));
  }
}

void TestSmallShape() {
  const CuckooLayout layout(20, 4);
  EXPECT(layout.num_buckets() == 12);
  CheckLayout(layout);
}

void TestRejectsBadArguments() {
  EXPECT(Throws<std::invalid_argument>([] { CuckooLayout bad(0, 1); }));
  EXPECT(Throws<std::invalid_argument>([] { CuckooLayout bad(5, 0); }));
  EXPECT(Throws<std::invalid_argument>([] { CuckooLayout bad(5, 6); }));
  const CuckooLayout layout(20, 4);
  EXPECT(Throws<std::out_of_range>([&] { (void)layout.bucket(12); }));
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
