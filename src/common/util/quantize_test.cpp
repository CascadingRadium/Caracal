#include "src/common/util/quantize.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdfloat>
#include <vector>

#include "src/testing/check.hpp"

namespace {

using caracal::common::util::kQuantMax;
using caracal::common::util::MaxQuantizedDistance;
using caracal::common::util::Quantize8;
using caracal::common::util::SquaredNorm;

void TestQuantizeScalar() {
  EXPECT(Quantize8(0.0F32) == 0);
  EXPECT(Quantize8(1.0F32) == kQuantMax);
  EXPECT(Quantize8(0.5F32) == 128);
  EXPECT(Quantize8(0.4F32) == 102);
  EXPECT(Quantize8(1.0F32 / 255.0F32) == 1);
  for (std::uint32_t v = 0; v <= kQuantMax; ++v) {
    EXPECT(Quantize8(static_cast<std::float32_t>(v) / 255.0F32) == v);
  }
}

void TestQuantizeClamps() {
  EXPECT(Quantize8(-0.5F32) == 0);
  EXPECT(Quantize8(2.0F32) == kQuantMax);
  EXPECT(Quantize8(std::numeric_limits<std::float32_t>::infinity()) ==
         kQuantMax);
  EXPECT(Quantize8(-std::numeric_limits<std::float32_t>::infinity()) == 0);
}

void TestQuantizeNaN() {
  const auto kNaN = std::numeric_limits<std::float32_t>::quiet_NaN();
  EXPECT(Quantize8(kNaN) == 0);
  EXPECT(Quantize8(-kNaN) == 0);
  EXPECT(Quantize8(std::numeric_limits<std::float32_t>::signaling_NaN()) == 0);
  const std::vector<std::float32_t> values = {1.0F32, kNaN, 0.4F32};
  EXPECT(Quantize8(values) == (std::vector<std::uint32_t>{255, 0, 102}));
}

void TestQuantizeVector() {
  const std::vector<std::float32_t> values = {0.0F32, 0.4F32, 1.0F32, 3.0F32};
  EXPECT(Quantize8(values) == (std::vector<std::uint32_t>{0, 102, 255, 255}));
  EXPECT(Quantize8(std::vector<std::float32_t>{}).empty());
}

void TestSquaredNorm() {
  EXPECT(SquaredNorm(std::vector<std::uint32_t>{}) == 0);
  EXPECT(SquaredNorm(std::vector<std::uint32_t>{3, 4}) == 25);
  EXPECT(SquaredNorm(std::vector<std::uint32_t>{12, 200, 0, 77}) == 46073);
  const std::vector<std::uint32_t> full(128, kQuantMax);
  EXPECT(SquaredNorm(full) == MaxQuantizedDistance(128));
}

}  // namespace

int main() {
  TestQuantizeScalar();
  TestQuantizeClamps();
  TestQuantizeNaN();
  TestQuantizeVector();
  TestSquaredNorm();
  std::puts("quantize_test: all checks passed");
  return 0;
}
