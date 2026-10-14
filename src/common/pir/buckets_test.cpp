#include "src/common/pir/buckets.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "psi/utils/cuckoo_index.h"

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

using caracal::common::pir::BucketLayout;
using caracal::common::pir::kBucketHashes;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// Every label is listed in exactly the distinct buckets its hashes pick,
// each bucket is sorted, cells round-trip, and the padding cell follows the
// labels.
void CheckLayout(const BucketLayout& layout) {
  const std::size_t buckets = layout.num_buckets();
  std::size_t largest = 0;
  for (std::size_t b = 0; b < buckets; ++b) {
    const auto labels = layout.bucket(b);
    CHECK(std::ranges::adjacent_find(labels, std::ranges::greater_equal{}) ==
          labels.end());  // strictly ascending
    CHECK(layout.padding_cell(b) == labels.size());
    for (std::size_t c = 0; c < labels.size(); ++c) {
      CHECK(layout.cell(b, labels[c]) == c);
    }
    largest = std::max(largest, labels.size());
  }
  CHECK(layout.capacity() == largest + 1);

  for (std::uint32_t s = 0; s < layout.num_labels(); ++s) {
    const psi::CuckooIndex::HashRoom room(layout.code(s));
    std::array<bool, 1024> picked{};
    CHECK(buckets <= picked.size());
    for (std::size_t i = 0; i < kBucketHashes; ++i) {
      picked[room.GetHash(i) % buckets] = true;
    }
    for (std::size_t b = 0; b < buckets; ++b) {
      CHECK(std::ranges::binary_search(layout.bucket(b), s) == picked[b]);
    }
  }
}

// SIFT-1M: 33,334 lists, nprobe 32.
void TestSiftShape() {
  const BucketLayout layout(33'334, 32);
  CHECK(layout.num_labels() == 33'334);
  CHECK(layout.batch_size() == 32);
  CHECK(layout.num_buckets() == 48);
  CHECK(layout.cuckoo_options().NumBins() == 48);
  CheckLayout(layout);
  std::printf("SIFT shape: %zu buckets, capacity %zu\n", layout.num_buckets(),
              layout.capacity());

  // Built from public values only: the same layout every time.
  const BucketLayout again(33'334, 32);
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    CHECK(std::ranges::equal(layout.bucket(b), again.bucket(b)));
  }
}

// The e2e tests' index: 20 lists, nprobe 4.
void TestSmallShape() {
  const BucketLayout layout(20, 4);
  CHECK(layout.num_buckets() == 12);
  CheckLayout(layout);
}

void TestRejectsBadArguments() {
  CHECK(Throws<std::invalid_argument>([] { BucketLayout bad(0, 1); }));
  CHECK(Throws<std::invalid_argument>([] { BucketLayout bad(5, 0); }));
  CHECK(Throws<std::invalid_argument>([] { BucketLayout bad(5, 6); }));
  const BucketLayout layout(20, 4);
  CHECK(Throws<std::out_of_range>([&] { (void)layout.bucket(12); }));
  CHECK(Throws<std::out_of_range>([&] { (void)layout.code(20); }));
  for (std::uint32_t s = 0; s < 20; ++s) {
    for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
      if (!std::ranges::binary_search(layout.bucket(b), s)) {
        CHECK(Throws<std::out_of_range>([&] { (void)layout.cell(b, s); }));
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
