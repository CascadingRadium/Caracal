#include "src/index/corpus.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/utils/random.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::index::Corpus;
using caracal::utils::UniformTable;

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

// Rows: {0, 0}, {3, 4}, {1, 1}. Static so the view stays valid.
Corpus SmallTable() {
  static const std::vector<std::float32_t> values = {0.0F32, 0.0F32, 3.0F32,
                                                     4.0F32, 1.0F32, 1.0F32};
  return Corpus(2, values);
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
  CHECK(Throws<std::invalid_argument>([&] { Corpus(0, two); }));
  CHECK(Throws<std::invalid_argument>([&] { Corpus(2, none); }));
  CHECK(Throws<std::invalid_argument>([&] { Corpus(2, three); }));  // 3 % 2
}

// A Corpus never copies: rows point into the caller's memory, and copying
// the Corpus still points there.
void TestViewsWithoutCopying() {
  const std::vector<std::float32_t> backing = {0.0F32, 1.0F32, 2.0F32, 3.0F32};
  const Corpus view(2, backing);
  CHECK(view.size() == 2);
  CHECK(view.vector(1).data() == backing.data() + 2);
  const Corpus copy = view;
  CHECK(copy.vector(1).data() == backing.data() + 2);
}

// The proof-of-concept size: 100,000 vectors of 128 dimensions.
void TestHundredThousandVectors() {
  const auto table_values = UniformTable(128, 100'000);
  const Corpus table(128, table_values);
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
  TestViewsWithoutCopying();
  TestHundredThousandVectors();
  std::puts("corpus_test: all checks passed");
  return 0;
}
