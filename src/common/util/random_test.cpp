#include "src/common/util/random.hpp"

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

using caracal::common::util::UniformTable;

void TestShapeAndRange() {
  const auto table = UniformTable(16, 1000);
  CHECK(table.size() == 16 * 1000);
  for (const std::float32_t value : table) {
    CHECK(value >= 0.0F32);
    CHECK(value < 1.0F32);
  }
}

void TestDeterministicPerSeed() {
  const auto a = UniformTable(16, 200, 7);
  const auto b = UniformTable(16, 200, 7);
  const auto c = UniformTable(16, 200, 8);
  CHECK(a == b);  // same seed, same table
  CHECK(a != c);  // different seed, different table
}

template <typename ExceptionT>
bool Throws(std::size_t dims, std::size_t num_vecs) {
  try {
    (void)UniformTable(dims, num_vecs);
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

void TestRejectsBadArguments() {
  CHECK(Throws<std::invalid_argument>(0, 10));
  CHECK(Throws<std::invalid_argument>(10, 0));
  CHECK(Throws<std::length_error>(static_cast<std::size_t>(-1), 2));
}

}  // namespace

int main() {
  TestShapeAndRange();
  TestDeterministicPerSeed();
  TestRejectsBadArguments();
  std::puts("random_test: all checks passed");
  return 0;
}
