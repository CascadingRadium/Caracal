// SPDX-License-Identifier: Apache-2.0
#include "src/data/vector_table.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/data/vector_generator.hpp"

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
using caracal::data::VectorTable;

// Runs `fn` and returns true if it throws exactly ExceptionT.
template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// Rows: {0, 0}, {3, 4}, {1, 1}.
VectorTable SmallTable() {
  return VectorTable(2, {0.0F32, 0.0F32, 3.0F32, 4.0F32, 1.0F32, 1.0F32});
}

void TestShape() {
  const VectorTable table = SmallTable();
  CHECK(table.dims() == 2);
  CHECK(table.size() == 3);
  CHECK(!table.empty());
}

void TestRowViews() {
  const VectorTable table = SmallTable();
  const auto row = table.row(1);
  CHECK(row.size() == 2);
  CHECK(row[0] == 3.0F32);
  CHECK(row[1] == 4.0F32);
  CHECK(Throws<std::out_of_range>([&] { (void)table.row(3); }));
}

void TestL2Squared() {
  const VectorTable table = SmallTable();
  const std::vector<std::float32_t> origin = {0.0F32, 0.0F32};
  CHECK(table.l2_squared(0, origin) == 0.0F32);
  CHECK(table.l2_squared(1, origin) == 25.0F32);  // 3^2 + 4^2
  CHECK(table.l2_squared(2, origin) == 2.0F32);

  // A row against itself is zero.
  const auto row = table.row(1);
  CHECK(table.l2_squared(1, row) == 0.0F32);

  const std::vector<std::float32_t> wrong_size = {1.0F32};
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)table.l2_squared(0, wrong_size); }));
  CHECK(Throws<std::out_of_range>([&] { (void)table.l2_squared(3, origin); }));
}

void TestRejectsBadShapes() {
  CHECK(
      Throws<std::invalid_argument>([] { VectorTable(0, {1.0F32, 2.0F32}); }));
  CHECK(Throws<std::invalid_argument>(
      [] { VectorTable(2, std::vector<std::float32_t>{}); }));
  CHECK(Throws<std::invalid_argument>([] {
    VectorTable(2, {1.0F32, 2.0F32, 3.0F32});
  }));  // 3 not multiple of 2
}

void TestMoveTransfersOwnership() {
  VectorTable original = SmallTable();
  VectorTable moved = std::move(original);
  CHECK(moved.size() == 3);
  CHECK(moved.row(2)[0] == 1.0F32);
  CHECK(original.size() == 0);  // moved-from table is empty, not stale
  CHECK(original.empty());
}

void TestBuiltFromVectorGenerator() {
  VectorGenerator data(4, 50);
  const VectorTable table(std::move(data));
  CHECK(table.dims() == 4);
  CHECK(table.size() == 50);
  CHECK(data.num_vecs() == 0);  // the source gave its table away

  // A second table from the now-empty source is rejected.
  CHECK(Throws<std::invalid_argument>(
      [&] { VectorTable again(std::move(data)); }));
}

void TestBorrowedViewDoesNotCopy() {
  auto storage =
      std::make_shared<std::vector<std::float32_t>>(std::vector<std::float32_t>{
          1.0F32, 2.0F32, 3.0F32, 4.0F32, 5.0F32, 6.0F32});
  const std::float32_t* base = storage->data();

  VectorTable table(3, std::span<const std::float32_t>(*storage), storage);
  CHECK(table.borrowed());
  CHECK(table.size() == 2);
  CHECK(table.row(1).data() == base + 3);  // points into the caller's memory

  // The table keeps the memory alive after the caller lets go.
  storage.reset();
  CHECK(table.row(1)[2] == 6.0F32);

  // Moving keeps the view valid and empties the source.
  VectorTable moved = std::move(table);
  CHECK(moved.row(0)[0] == 1.0F32);
  CHECK(table.size() == 0);

  CHECK(!SmallTable().borrowed());
  CHECK(Throws<std::invalid_argument>([] {
    const std::vector<std::float32_t> v = {1.0F32, 2.0F32};
    VectorTable bad(2, std::span<const std::float32_t>(v), nullptr);
  }));
  CHECK(Throws<std::invalid_argument>([] {
    auto v = std::make_shared<std::vector<std::float32_t>>(3, 0.0F32);
    VectorTable bad(2, std::span<const std::float32_t>(*v), v);  // 3 % 2 != 0
  }));
}

// The proof-of-concept size: 100,000 vectors of 128 dimensions.
void TestHundredThousandVectors() {
  const VectorTable table(VectorGenerator(128, 100'000));
  CHECK(table.size() == 100'000);
  CHECK(table.dims() == 128);

  const auto last = table.row(99'999);
  CHECK(last.size() == 128);
  CHECK(Throws<std::out_of_range>([&] { (void)table.row(100'000); }));

  // Distance of a vector to itself is exactly zero.
  CHECK(table.l2_squared(12'345, table.row(12'345)) == 0.0F32);
}

}  // namespace

int main() {
  TestShape();
  TestRowViews();
  TestL2Squared();
  TestRejectsBadShapes();
  TestMoveTransfersOwnership();
  TestBuiltFromVectorGenerator();
  TestBorrowedViewDoesNotCopy();
  TestHundredThousandVectors();
  std::puts("vector_table_test: all checks passed");
  return 0;
}
