#include "src/common/pir/pack_layout.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::common::pir::kMaxDims;
using caracal::common::pir::kPirPolyDegree;
using caracal::common::pir::PackedPointValues;
using caracal::common::pir::PadValue;
using caracal::common::pir::PointsPerPlaintext;

void TestPackedPointValues() {
  EXPECT(PackedPointValues(1) == 7);
  EXPECT(PackedPointValues(50) == 56);
  EXPECT(PackedPointValues(96) == 102);
  EXPECT(PackedPointValues(128) == 134);
  EXPECT(PackedPointValues(kMaxDims) == kPirPolyDegree);
}

void TestPointsPerPlaintext() {
  EXPECT(PointsPerPlaintext(1) == 585);
  EXPECT(PointsPerPlaintext(50) == 73);
  EXPECT(PointsPerPlaintext(96) == 40);
  EXPECT(PointsPerPlaintext(128) == 30);
  EXPECT(PointsPerPlaintext(kMaxDims) == 1);
}

void TestEveryWidthFillsOnePlaintext() {
  for (std::size_t d = 1; d <= kMaxDims; ++d) {
    const std::size_t m = PointsPerPlaintext(d);
    EXPECT(m >= 1);
    EXPECT(m * PackedPointValues(d) <= kPirPolyDegree);
    EXPECT((m + 1) * PackedPointValues(d) > kPirPolyDegree);
  }
}

void TestRejectsUnsupportedDims() {
  EXPECT(Throws<std::invalid_argument>([] { (void)PointsPerPlaintext(0); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)PointsPerPlaintext(kMaxDims + 1); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)PointsPerPlaintext(kPirPolyDegree); }));
}

void TestPadValue() {
  EXPECT(PadValue(0) == 1);
  EXPECT(PadValue(1) == 5);
  EXPECT(PadValue(0xFF) == 1021);
  EXPECT(Throws<std::invalid_argument>([] { (void)PadValue(0x100); }));
}

}  // namespace

int main() {
  TestPackedPointValues();
  TestPointsPerPlaintext();
  TestEveryWidthFillsOnePlaintext();
  TestRejectsUnsupportedDims();
  TestPadValue();
  std::puts("pack_layout_test: all checks passed");
  return 0;
}
