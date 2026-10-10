#include "src/snapshot/pir_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/algo/kmeans.hpp"
#include "src/index/corpus.hpp"
#include "src/index/index.hpp"
#include "src/index/io/index_write.hpp"
#include "src/utils/quantize.hpp"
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

using namespace caracal::snapshot;
using caracal::algo::KMeans;
using caracal::index::Corpus;
using caracal::index::Index;
using caracal::utils::UniformTable;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

std::filesystem::path TempDir() {
  const char* dir = std::getenv("TEST_TMPDIR");
  return dir != nullptr ? std::filesystem::path(dir)
                        : std::filesystem::temp_directory_path();
}

// Writes `num_vecs` random `dims`-d vectors clustered into `num_clusters`
// lists to `name`, and maps it.
Index MakeIndex(const char* name, std::size_t dims, std::size_t num_vecs,
                std::size_t num_clusters) {
  const auto values = UniformTable(dims, num_vecs);
  const Corpus table = Corpus::CreateTemp(dims, values);
  const auto path = TempDir() / name;
  caracal::index::WriteIndex(
      path, KMeans({.num_clusters = num_clusters}).fit(table), table);
  return Index(path);
}

Index MakeIndex() { return MakeIndex("pir_layout.bin", 16, 2000, 20); }

// Every point of every list unpacks to its ID, quantized coordinates and
// norm; the tail of shorter lists is padding.
void TestPackUnpackRoundTrip() {
  const Index index = MakeIndex();
  const PirLayout layout = MakePirLayout(index);
  CHECK(layout.dims == 16);
  CHECK(layout.point_values() == 16 + 6);
  std::size_t longest = 0;
  for (std::size_t l = 0; l < index.num_lists(); ++l) {
    longest = std::max(longest, index.list_size(l));
  }
  CHECK(layout.points_per_list == longest);

  const auto elements = PackLists(index, layout);
  const std::size_t ev = layout.element_values();
  CHECK(elements.size() == index.num_lists() * ev);
  CHECK(std::all_of(elements.begin(), elements.end(),
                    [](std::uint32_t v) { return v <= 0xFF; }));

  std::size_t padding = 0;
  for (std::size_t l = 0; l < index.num_lists(); ++l) {
    const auto element = std::span(elements).subspan(l * ev, ev);
    const auto members = index.list(l);
    for (std::size_t i = 0; i < layout.points_per_list; ++i) {
      const PirPoint p = UnpackPoint(layout, element, i);
      if (i < members.size()) {
        const auto q =
            caracal::utils::Quantize8(index.corpus().vector(members[i]));
        CHECK(p.id == members[i]);
        CHECK(p.coords == q);
        CHECK(p.norm == caracal::utils::SquaredNorm(q));
      } else {
        ++padding;
        CHECK(p.id == kPirPaddingId);
        CHECK(std::all_of(p.coords.begin(), p.coords.end(),
                          [](std::uint32_t c) { return c == 0; }));
        CHECK(p.norm == caracal::utils::MaxQuantizedDistance(16));
      }
    }
  }
  CHECK(padding == index.num_lists() * longest - index.num_vectors());

  // PackList gives the same element as PackLists.
  for (const std::size_t l : {0UL, 7UL, index.num_lists() - 1}) {
    const auto one = PackList(index, layout, l);
    CHECK(std::equal(one.begin(), one.end(), elements.begin() + l * ev));
  }
  CHECK(Throws<std::out_of_range>(
      [&] { (void)PackList(index, layout, index.num_lists()); }));
}

void TestRejectsBadInput() {
  const Index index = MakeIndex();
  const PirLayout layout = MakePirLayout(index);
  const auto elements = PackLists(index, layout);
  const auto first = std::span(elements).first(layout.element_values());

  CHECK(Throws<std::invalid_argument>(
      [&] { (void)UnpackPoint(layout, first.first(5), 0); }));
  CHECK(Throws<std::out_of_range>(
      [&] { (void)UnpackPoint(layout, first, layout.points_per_list); }));
  std::vector<std::uint32_t> bad(first.begin(), first.end());
  bad[0] = 256;
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)UnpackPoint(layout, bad, 0); }));

  // 259 dims: 259 * 255^2 >= 2^24, so norms no longer fit in 3 bytes.
  const Index wide_index = MakeIndex("pir_layout_wide.bin", 259, 10, 2);
  CHECK(
      Throws<std::invalid_argument>([&] { (void)MakePirLayout(wide_index); }));
}

}  // namespace

int main() {
  TestPackUnpackRoundTrip();
  TestRejectsBadInput();
  std::puts("pir_layout_test: all checks passed");
  return 0;
}
