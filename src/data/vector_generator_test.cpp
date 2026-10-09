// SPDX-License-Identifier: Apache-2.0
#include "src/data/vector_generator.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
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

using caracal::data::VectorGenerator;

void TestShapeAndRelease() {
  VectorGenerator data(8, 100);
  CHECK(data.dims() == 8);
  CHECK(data.num_vecs() == 100);

  const std::vector<std::float32_t> table = std::move(data).release();
  CHECK(table.size() == 8 * 100);
  CHECK(data.num_vecs() == 0);  // documented state after release()
}

void TestValuesInUnitRange() {
  const auto table = VectorGenerator(16, 1000).release();
  for (const std::float32_t value : table) {
    CHECK(value >= 0.0F32);
    CHECK(value < 1.0F32);
  }
}

void TestDeterministicPerSeed() {
  const auto a = VectorGenerator(16, 200, 7).release();
  const auto b = VectorGenerator(16, 200, 7).release();
  const auto c = VectorGenerator(16, 200, 8).release();
  CHECK(a == b);  // same seed, same table
  CHECK(a != c);  // different seed, different table
}

void TestRejectsBadArguments() {
  bool threw = false;
  try {
    VectorGenerator bad(0, 10);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    VectorGenerator bad(10, 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    VectorGenerator bad(static_cast<std::size_t>(-1), 2);
  } catch (const std::length_error&) {
    threw = true;
  }
  CHECK(threw);
}

// The proof-of-concept size: 100,000 vectors of 128 dimensions (about 51 MB).
void TestHundredThousandVectors() {
  constexpr std::size_t kDims = 128;
  constexpr std::size_t kNumVecs = 100'000;

  VectorGenerator data(kDims, kNumVecs);
  CHECK(data.num_vecs() == kNumVecs);

  const auto table = std::move(data).release();
  CHECK(table.size() == kDims * kNumVecs);
  for (const std::float32_t value : table) {
    CHECK(value >= 0.0F32 && value < 1.0F32);
  }
}

}  // namespace

int main() {
  TestShapeAndRelease();
  TestValuesInUnitRange();
  TestDeterministicPerSeed();
  TestRejectsBadArguments();
  TestHundredThousandVectors();
  std::puts("vector_generator_test: all checks passed");
  return 0;
}
