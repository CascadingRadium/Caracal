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
using caracal::server::index::Corpus;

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
Corpus SmallTable() {
  static const std::vector<std::float32_t> values = {0.0F32, 0.0F32, 3.0F32,
                                                     4.0F32, 1.0F32, 1.0F32};
  return Corpus::CreateTemp(2, values);
}

void TestShape() {
  const Corpus table = SmallTable();
  CHECK(table.dims() == 2);
  CHECK(table.size() == 3);
  CHECK(!table.empty());
}

void TestRowViews() {
  const Corpus table = SmallTable();
  const auto row = table.vector(1);
  CHECK(row.size() == 2);
  CHECK(row[0] == 3.0F32);
  CHECK(row[1] == 4.0F32);
  CHECK(Throws<std::out_of_range>([&] { (void)table.vector(3); }));
}

void TestRejectsBadShapes() {
  const std::vector<std::float32_t> two = {1.0F32, 2.0F32};
  const std::vector<std::float32_t> three = {1.0F32, 2.0F32, 3.0F32};
  const std::vector<std::float32_t> none;
  CHECK(
      Throws<std::invalid_argument>([&] { (void)Corpus::CreateTemp(0, two); }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)Corpus::CreateTemp(2, none); }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)Corpus::CreateTemp(2, three); }));  // 3 % 2
}

std::filesystem::path TempDir() {
  const char* dir = std::getenv("TEST_TMPDIR");
  return dir != nullptr ? std::filesystem::path(dir)
                        : std::filesystem::temp_directory_path();
}

// A corpus over a file with a prefix: rows start at `offset`, and the corpus
// exposes the file, offset and length a kernel-side copy needs.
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
  CHECK(corpus.size() == 2);
  CHECK(corpus.vector(1)[0] == 2.0F32);
  CHECK(corpus.offset() == prefix.size());
  CHECK(corpus.byte_size() == rows.size() * sizeof(std::float32_t));
  CHECK(corpus.fd() >= 0);

  CHECK(Throws<std::invalid_argument>([&] {
    Corpus(
        caracal::common::io::ReadIO(path, caracal::common::io::ReadMode::kMap),
        2, 6);
  }));  // not 4-byte aligned
  CHECK(Throws<std::invalid_argument>([&] {
    Corpus(
        caracal::common::io::ReadIO(path, caracal::common::io::ReadMode::kCopy),
        2, 8);
  }));  // not mapped
}

// Vectors stored out of ID order: `ids[i]` names the vector at position i, and
// vector(id) finds it through the lookup.
void TestIdsMapVectors() {
  const auto path = TempDir() / "corpus_ids.bin";
  // Six 1-D vectors; the one at position i has value 10 * i.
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
  CHECK(corpus.size() == 6);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    CHECK(corpus.vector(ids[i])[0] == 10.0F32 * static_cast<float>(i));
  }
  CHECK(Throws<std::out_of_range>([&] { (void)corpus.vector(6); }));

  const std::vector<std::uint32_t> too_few = {0, 1, 2};
  const std::vector<std::uint32_t> out_of_range = {0, 1, 2, 3, 4, 6};
  CHECK(Throws<std::invalid_argument>([&] { (void)open(too_few); }));
  CHECK(Throws<std::invalid_argument>([&] { (void)open(out_of_range); }));
}

// The corpus owns its mapping: moving it keeps rows valid.
void TestMoveKeepsRows() {
  Corpus moved = SmallTable();
  const Corpus other = std::move(moved);
  CHECK(other.size() == 3);
  CHECK(other.vector(1)[1] == 4.0F32);
}

// The proof-of-concept size: 100,000 vectors of 128 dimensions.
void TestHundredThousandVectors() {
  const Corpus table = Corpus::CreateTemp(128, UniformTable(128, 100'000));
  CHECK(table.size() == 100'000);
  CHECK(table.dims() == 128);

  const auto last = table.vector(99'999);
  CHECK(last.size() == 128);
  CHECK(Throws<std::out_of_range>([&] { (void)table.vector(100'000); }));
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
