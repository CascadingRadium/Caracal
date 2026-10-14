#include "src/server/index/pack_layout.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::pir::kPirPolyDegree;
using caracal::server::index::kMaxDims;
using caracal::server::index::PackedPointValues;
using caracal::server::index::PointsPerPlaintext;

template <typename E, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const E&) {
    return true;
  }
  return false;
}

void TestPackedPointValues() {
  CHECK(PackedPointValues(1) == 7);
  CHECK(PackedPointValues(50) == 56);
  CHECK(PackedPointValues(96) == 102);
  CHECK(PackedPointValues(128) == 134);
  CHECK(PackedPointValues(kMaxDims) == kPirPolyDegree);
}

void TestPointsPerPlaintext() {
  CHECK(PointsPerPlaintext(1) == 585);
  CHECK(PointsPerPlaintext(50) == 73);
  CHECK(PointsPerPlaintext(96) == 40);
  CHECK(PointsPerPlaintext(128) == 30);
  CHECK(PointsPerPlaintext(kMaxDims) == 1);
}

void TestEveryWidthFillsOnePlaintext() {
  for (std::size_t d = 1; d <= kMaxDims; ++d) {
    const std::size_t m = PointsPerPlaintext(d);
    CHECK(m >= 1);
    CHECK(m * PackedPointValues(d) <= kPirPolyDegree);
    CHECK((m + 1) * PackedPointValues(d) > kPirPolyDegree);
  }
}

void TestRejectsUnsupportedDims() {
  CHECK(Throws<std::invalid_argument>([] { (void)PointsPerPlaintext(0); }));
  CHECK(Throws<std::invalid_argument>(
      [] { (void)PointsPerPlaintext(kMaxDims + 1); }));
  CHECK(Throws<std::invalid_argument>(
      [] { (void)PointsPerPlaintext(kPirPolyDegree); }));
}

}  // namespace

int main() {
  TestPackedPointValues();
  TestPointsPerPlaintext();
  TestEveryWidthFillsOnePlaintext();
  TestRejectsUnsupportedDims();
  std::puts("pack_layout_test: all checks passed");
  return 0;
}
