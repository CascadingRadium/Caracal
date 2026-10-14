#include "src/common/util/random.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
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

using caracal::common::util::AesCtrRng;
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

// Each instance draws a fresh key, so two streams differ.
void TestFreshKeys() {
  AesCtrRng a, b;
  CHECK(a() != b());
}

// Works with std::shuffle, and the bits look balanced.
void TestShuffleAndBalance() {
  std::vector<std::uint32_t> perm(33334);
  std::iota(perm.begin(), perm.end(), 0U);
  AesCtrRng rng;
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<std::uint32_t> sorted = perm;
  std::ranges::sort(sorted);
  for (std::uint32_t i = 0; i < sorted.size(); ++i) {
    CHECK(sorted[i] == i);
  }
  std::size_t moved = 0;
  for (std::uint32_t i = 0; i < perm.size(); ++i) {
    moved += perm[i] != i;
  }
  CHECK(moved > perm.size() * 99 / 100);

  std::size_t ones = 0;
  constexpr std::size_t kDraws = 100000;
  for (std::size_t i = 0; i < kDraws; ++i) {
    ones += static_cast<std::size_t>(std::popcount(rng()));
  }
  const double mean = static_cast<double>(ones) / kDraws;
  CHECK(mean > 31.9 && mean < 32.1);
}

}  // namespace

int main() {
  TestShapeAndRange();
  TestDeterministicPerSeed();
  TestRejectsBadArguments();
  TestFreshKeys();
  TestShuffleAndBalance();
  std::puts("random_test: all checks passed");
  return 0;
}
