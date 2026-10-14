#include "src/common/util/quantize.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdfloat>
#include <vector>

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::util::kQuantMax;
using caracal::common::util::MaxQuantizedDistance;
using caracal::common::util::Quantize8;
using caracal::common::util::SquaredNorm;

// round(x * 255): ends of [0, 1] map to 0 and 255, halves round away from 0.
void TestQuantizeScalar() {
  CHECK(Quantize8(0.0F32) == 0);
  CHECK(Quantize8(1.0F32) == kQuantMax);
  CHECK(Quantize8(0.5F32) == 128);  // 127.5 rounds up
  CHECK(Quantize8(0.4F32) == 102);  // 102.0
  CHECK(Quantize8(1.0F32 / 255.0F32) == 1);
  // SIFT-style input (integer / 255) comes back exactly.
  for (std::uint32_t v = 0; v <= kQuantMax; ++v) {
    CHECK(Quantize8(static_cast<std::float32_t>(v) / 255.0F32) == v);
  }
}

// Out of [0, 1] clamps instead of wrapping.
void TestQuantizeClamps() {
  CHECK(Quantize8(-0.5F32) == 0);
  CHECK(Quantize8(2.0F32) == kQuantMax);
  CHECK(Quantize8(std::numeric_limits<std::float32_t>::infinity()) ==
        kQuantMax);
  CHECK(Quantize8(-std::numeric_limits<std::float32_t>::infinity()) == 0);
}

// NaN maps to 0 (both signs, quiet or signaling), alone or inside a vector.
void TestQuantizeNaN() {
  const auto kNaN = std::numeric_limits<std::float32_t>::quiet_NaN();
  CHECK(Quantize8(kNaN) == 0);
  CHECK(Quantize8(-kNaN) == 0);
  CHECK(Quantize8(std::numeric_limits<std::float32_t>::signaling_NaN()) == 0);
  const std::vector<std::float32_t> values = {1.0F32, kNaN, 0.4F32};
  CHECK(Quantize8(values) == (std::vector<std::uint32_t>{255, 0, 102}));
}

void TestQuantizeVector() {
  const std::vector<std::float32_t> values = {0.0F32, 0.4F32, 1.0F32, 3.0F32};
  CHECK(Quantize8(values) == (std::vector<std::uint32_t>{0, 102, 255, 255}));
  CHECK(Quantize8(std::vector<std::float32_t>{}).empty());
}

void TestSquaredNorm() {
  CHECK(SquaredNorm(std::vector<std::uint32_t>{}) == 0);
  CHECK(SquaredNorm(std::vector<std::uint32_t>{3, 4}) == 25);
  // 12^2 + 200^2 + 0^2 + 77^2.
  CHECK(SquaredNorm(std::vector<std::uint32_t>{12, 200, 0, 77}) == 46073);
  // All 255s reach the bound without overflowing 32 bits on the way.
  const std::vector<std::uint32_t> full(128, kQuantMax);
  CHECK(SquaredNorm(full) == MaxQuantizedDistance(128));
}

// d * 255^2: 128 dims fit Panther's t = 2^24, 259 do not.
void TestMaxQuantizedDistance() {
  static_assert(MaxQuantizedDistance(0) == 0);
  static_assert(MaxQuantizedDistance(1) == 65025);
  CHECK(MaxQuantizedDistance(128) == 8323200);
  CHECK(MaxQuantizedDistance(128) < (std::uint64_t{1} << 24));
  CHECK(MaxQuantizedDistance(259) >= (std::uint64_t{1} << 24));
}

}  // namespace

int main() {
  TestQuantizeScalar();
  TestQuantizeClamps();
  TestQuantizeNaN();
  TestQuantizeVector();
  TestSquaredNorm();
  TestMaxQuantizedDistance();
  std::puts("quantize_test: all checks passed");
  return 0;
}
