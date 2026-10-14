#include "src/common/util/distance.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/testing/check.hpp"

namespace {

using caracal::common::util::L2Squared;

void TestL2Squared() {
  const std::vector<std::float32_t> a = {0.0F32, 0.0F32};
  const std::vector<std::float32_t> b = {3.0F32, 4.0F32};
  EXPECT(L2Squared(a, b) == 25.0F32);
  EXPECT(L2Squared(b, b) == 0.0F32);

  bool threw = false;
  try {
    const std::vector<std::float32_t> c = {1.0F32};
    (void)L2Squared(a, c);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT(threw);
}

}  // namespace

int main() {
  TestL2Squared();
  std::puts("distance_test: all checks passed");
  return 0;
}
