#include "src/server/index/corpus.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/io/read_io.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/util/random.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::TempDir;
using caracal::testing::Throws;

using caracal::common::util::UniformTable;
using caracal::server::index::Corpus;

Corpus SmallTable() {
  static const std::vector<std::float32_t> values = {0.0F32, 0.0F32, 3.0F32,
                                                     4.0F32, 1.0F32, 1.0F32};
  return Corpus::CreateTemp(2, values);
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
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)Corpus::CreateTemp(0, two); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Corpus::CreateTemp(2, none); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Corpus::CreateTemp(2, three); }));
}

void TestFileBackedWithOffset() {
  const auto path = TempDir() / "corpus_offset.bin";
  const std::vector<std::uint8_t> prefix = {9, 9, 9, 9, 9, 9, 9, 9};
  const std::vector<std::float32_t> rows = {0.0F32, 1.0F32, 2.0F32, 3.0F32};
  std::vector<std::uint8_t> bytes = prefix;
  const auto* raw = reinterpret_cast<const std::uint8_t*>(rows.data());
  bytes.insert(bytes.end(), raw, raw + rows.size() * sizeof(std::float32_t));
  {
    caracal::common::io::WriteIO out(path);
    out.Write(bytes);
    out.Close();
  }

  const Corpus corpus(
      caracal::common::io::ReadIO(path, caracal::common::io::ReadMode::kMap), 2,
      prefix.size());
  EXPECT(corpus.size() == 2);
  EXPECT(corpus.vector(1)[0] == 2.0F32);
  EXPECT(corpus.offset() == prefix.size());
  EXPECT(corpus.fd() >= 0);

  EXPECT(Throws<std::invalid_argument>([&] {
    Corpus(
        caracal::common::io::ReadIO(path, caracal::common::io::ReadMode::kMap),
        2, 6);
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    Corpus(
        caracal::common::io::ReadIO(path, caracal::common::io::ReadMode::kCopy),
        2, 8);
  }));
}

void TestIdsMapVectors() {
  const auto path = TempDir() / "corpus_ids.bin";
  const std::vector<std::float32_t> stored = {0.0F32,  10.0F32, 20.0F32,
                                              30.0F32, 40.0F32, 50.0F32};
  {
    caracal::common::io::WriteIO out(path);
    out.Write({reinterpret_cast<const std::uint8_t*>(stored.data()),
               stored.size() * sizeof(std::float32_t)});
    out.Close();
  }
  const auto open = [&](std::span<const std::uint32_t> ids) {
    return Corpus(
        caracal::common::io::ReadIO(path, caracal::common::io::ReadMode::kMap),
        1, 0, ids);
  };

  const std::vector<std::uint32_t> ids = {3, 5, 0, 1, 4, 2};
  const Corpus corpus = open(ids);
  EXPECT(corpus.size() == 6);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    EXPECT(corpus.vector(ids[i])[0] == 10.0F32 * static_cast<float>(i));
  }
  EXPECT(Throws<std::out_of_range>([&] { (void)corpus.vector(6); }));

  const std::vector<std::uint32_t> too_few = {0, 1, 2};
  const std::vector<std::uint32_t> out_of_range = {0, 1, 2, 3, 4, 6};
  EXPECT(Throws<std::invalid_argument>([&] { (void)open(too_few); }));
  EXPECT(Throws<std::invalid_argument>([&] { (void)open(out_of_range); }));
}

void TestMoveKeepsRows() {
  Corpus moved = SmallTable();
  const Corpus other = std::move(moved);
  EXPECT(other.size() == 3);
  EXPECT(other.vector(1)[1] == 4.0F32);
}

void TestHundredThousandVectors() {
  const Corpus table = Corpus::CreateTemp(128, UniformTable(128, 100'000));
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
  TestFileBackedWithOffset();
  TestIdsMapVectors();
  TestMoveKeepsRows();
  TestHundredThousandVectors();
  std::puts("corpus_test: all checks passed");
  return 0;
}
