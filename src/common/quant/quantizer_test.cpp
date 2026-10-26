#include "src/common/quant/quantizer.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdfloat>
#include <vector>

#include "src/testing/check.hpp"

namespace {

using caracal::common::quant::kCodeMax;
using caracal::common::quant::MakeQuantizer;
using caracal::common::quant::MaxQuantizedDistance;
using caracal::common::quant::Quantizer;
using caracal::common::quant::SquaredNorm;

std::uint32_t One(const Quantizer& quantizer, std::float32_t x) {
  return quantizer.Quantize(std::vector<std::float32_t>{x}).at(0);
}

void TestQuantizeScalar(const Quantizer& q) {
  EXPECT(One(q, 0.0F32) == 0);
  EXPECT(One(q, 1.0F32) == kCodeMax);
  EXPECT(One(q, 0.5F32) == 128);
  EXPECT(One(q, 0.4F32) == 102);
  EXPECT(One(q, 1.0F32 / 255.0F32) == 1);
  for (std::uint32_t v = 0; v <= kCodeMax; ++v) {
    EXPECT(One(q, static_cast<std::float32_t>(v) / 255.0F32) == v);
  }
}

void TestQuantizeClamps(const Quantizer& q) {
  EXPECT(One(q, -0.5F32) == 0);
  EXPECT(One(q, 2.0F32) == kCodeMax);
  EXPECT(One(q, std::numeric_limits<std::float32_t>::infinity()) == kCodeMax);
  EXPECT(One(q, -std::numeric_limits<std::float32_t>::infinity()) == 0);
}

void TestQuantizeNaN(const Quantizer& q) {
  const auto kNaN = std::numeric_limits<std::float32_t>::quiet_NaN();
  EXPECT(One(q, kNaN) == 0);
  EXPECT(One(q, -kNaN) == 0);
  EXPECT(One(q, std::numeric_limits<std::float32_t>::signaling_NaN()) == 0);
  const std::vector<std::float32_t> values = {1.0F32, kNaN, 0.4F32};
  EXPECT(q.Quantize(values) == (std::vector<std::uint32_t>{255, 0, 102}));
}

void TestQuantizeVector(const Quantizer& q) {
  const std::vector<std::float32_t> values = {0.0F32, 0.4F32, 1.0F32, 3.0F32};
  EXPECT(q.Quantize(values) == (std::vector<std::uint32_t>{0, 102, 255, 255}));
  EXPECT(q.Quantize(std::vector<std::float32_t>{}).empty());
}

void TestSquaredNorm() {
  EXPECT(SquaredNorm(std::vector<std::uint32_t>{}) == 0);
  EXPECT(SquaredNorm(std::vector<std::uint32_t>{3, 4}) == 25);
  EXPECT(SquaredNorm(std::vector<std::uint32_t>{12, 200, 0, 77}) == 46073);
  const std::vector<std::uint32_t> full(128, kCodeMax);
  EXPECT(SquaredNorm(full) == MaxQuantizedDistance(128));
}

}  // namespace

int main() {
  const std::unique_ptr<const Quantizer> quantizer = MakeQuantizer();
  TestQuantizeScalar(*quantizer);
  TestQuantizeClamps(*quantizer);
  TestQuantizeNaN(*quantizer);
  TestQuantizeVector(*quantizer);
  TestSquaredNorm();
  std::puts("quantizer_test: all checks passed");
  return 0;
}
