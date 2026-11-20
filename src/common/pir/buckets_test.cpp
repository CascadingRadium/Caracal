#include "src/common/pir/buckets.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "src/testing/check.hpp"

namespace {

using caracal::common::pir::BucketLayout;
using caracal::testing::Throws;

void CheckLayout(std::size_t num_lists, std::size_t num_buckets) {
  const BucketLayout layout(num_lists, num_buckets);
  EXPECT(layout.num_lists() == num_lists);
  EXPECT(layout.num_buckets() == num_buckets);

  std::vector<int> seen(num_lists, 0);
  std::size_t total = 0;
  std::size_t largest = 0;
  for (std::size_t b = 0; b < num_buckets; ++b) {
    const std::size_t size = layout.bucket_size(b);
    EXPECT(layout.padding_cell(b) == size);
    EXPECT(size >= 1);
    EXPECT(size + 1 >= layout.bucket_size(0));
    if (b > 0) {
      EXPECT(size <= layout.bucket_size(b - 1));
    }
    for (std::size_t c = 0; c < size; ++c) {
      const std::uint32_t label = layout.label(b, c);
      EXPECT(label < num_lists);
      EXPECT(layout.bucket_of(label) == b);
      EXPECT(layout.cell_of(label) == c);
      ++seen[label];
    }
    EXPECT(Throws<std::out_of_range>([&] { (void)layout.label(b, size); }));
    total += size;
    largest = size > largest ? size : largest;
  }
  EXPECT(total == num_lists);
  for (const int count : seen) {
    EXPECT(count == 1);
  }
  EXPECT(layout.capacity() == largest + 1);
  EXPECT(layout.capacity() == (num_lists + num_buckets - 1) / num_buckets + 1);
}

void TestLayouts() {
  CheckLayout(1, 1);
  CheckLayout(2, 1);
  CheckLayout(9, 3);
  CheckLayout(10, 3);
  CheckLayout(11, 3);
  CheckLayout(20, 4);
  CheckLayout(33334, 183);
  CheckLayout(100, 100);
}

void TestSizesArePublic() {
  const BucketLayout layout(10, 3);
  EXPECT(layout.bucket_size(0) == 4);
  EXPECT(layout.bucket_size(1) == 3);
  EXPECT(layout.bucket_size(2) == 3);
  EXPECT(layout.label(0, 3) == 9);
  EXPECT(layout.label(2, 1) == 5);
  EXPECT(layout.capacity() == 5);
}

void TestRejects() {
  EXPECT(Throws<std::invalid_argument>([] { (void)BucketLayout(10, 0); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)BucketLayout(3, 4); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)BucketLayout(0, 0); }));
  EXPECT(Throws<std::invalid_argument>([] {
    (void)BucketLayout(
        std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1, 2);
  }));
  const BucketLayout layout(10, 3);
  EXPECT(Throws<std::out_of_range>([&] { (void)layout.bucket_size(3); }));
  EXPECT(Throws<std::out_of_range>([&] { (void)layout.bucket_of(10); }));
  EXPECT(Throws<std::out_of_range>([&] { (void)layout.cell_of(10); }));
}

void TestLayoutNames() {
  using caracal::common::pir::LayoutKind;
  using caracal::common::pir::LayoutName;
  using caracal::common::pir::ParseLayout;
  for (const LayoutKind kind : {LayoutKind::kColoring, LayoutKind::kCuckoo}) {
    EXPECT(ParseLayout(LayoutName(kind)) == kind);
  }
  EXPECT(LayoutName(LayoutKind::kColoring) == "coloring");
  EXPECT(LayoutName(LayoutKind::kCuckoo) == "cuckoo");
  EXPECT(Throws<std::invalid_argument>([] { (void)ParseLayout(""); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)ParseLayout("Cuckoo"); }));
}

}  // namespace

int main() {
  TestLayouts();
  TestSizesArePublic();
  TestRejects();
  TestLayoutNames();
  return 0;
}
