#include "src/common/util/distance.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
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

using caracal::common::util::L2Squared;

void TestL2Squared() {
  const std::vector<std::float32_t> a = {0.0F32, 0.0F32};
  const std::vector<std::float32_t> b = {3.0F32, 4.0F32};
  CHECK(L2Squared(a, b) == 25.0F32);
  CHECK(L2Squared(b, b) == 0.0F32);

  bool threw = false;
  try {
    const std::vector<std::float32_t> c = {1.0F32};
    (void)L2Squared(a, c);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  TestL2Squared();
  std::puts("distance_test: all checks passed");
  return 0;
}
