#include "src/server/index/corpus.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/server/testing/temp_corpus.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using caracal::testing::Throws;

using caracal::server::index::Corpus;

Corpus SmallTable() {
  static const std::vector<std::float32_t> values = {0.0F32, 0.0F32, 3.0F32,
                                                     4.0F32, 1.0F32, 1.0F32};
  return caracal::server::testing::TempCorpus(2, values);
}

void TestShape() {
  const Corpus table = SmallTable();
  EXPECT(table.dims() == 2);
  EXPECT(table.size() == 3);
}

void TestRowViews() {
  const Corpus table = SmallTable();
  const auto row = table.vector(1);
  EXPECT(row.size() == 2);
  EXPECT(row[0] == 3.0F32);
  EXPECT(row[1] == 4.0F32);
  EXPECT(Throws<std::out_of_range>([&] { (void)table.vector(3); }));
}

void TestRejectsBadShapes() {
  const std::vector<std::float32_t> two = {1.0F32, 2.0F32};
  const std::vector<std::float32_t> three = {1.0F32, 2.0F32, 3.0F32};
  const std::vector<std::float32_t> none;
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)caracal::server::testing::TempCorpus(0, two); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)caracal::server::testing::TempCorpus(2, none); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)caracal::server::testing::TempCorpus(2, three); }));
}

void TestMoveKeepsRows() {
  Corpus moved = SmallTable();
  const Corpus other = std::move(moved);
  EXPECT(other.size() == 3);
  EXPECT(other.vector(1)[1] == 4.0F32);
}

void TestHundredThousandVectors() {
  const Corpus table = caracal::server::testing::TempCorpus(
      128, caracal::testing::UniformTable(128, 100'000));
  EXPECT(table.size() == 100'000);
  EXPECT(table.dims() == 128);

  const auto last = table.vector(99'999);
  EXPECT(last.size() == 128);
  EXPECT(Throws<std::out_of_range>([&] { (void)table.vector(100'000); }));
}

}  // namespace

int main() {
  TestShape();
  TestRowViews();
  TestRejectsBadShapes();
  TestMoveKeepsRows();
  TestHundredThousandVectors();
  std::puts("corpus_test: all checks passed");
  return 0;
}
