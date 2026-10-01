// SPDX-License-Identifier: Apache-2.0
#include "src/api/query_service.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/algo/kmeans.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"
#include "src/io/io.hpp"
#include "src/ivf/ivf_index.hpp"

namespace {

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,         \
                   __LINE__, #cond);                                      \
      std::exit(1);                                                       \
    }                                                                     \
  } while (false)

using caracal::algo::KMeans;
using caracal::api::QueryService;
using caracal::data::VectorGenerator;
using caracal::data::VectorId;
using caracal::data::VectorTable;
using caracal::io::IO;
using caracal::ivf::IvfIndex;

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

// Builds a 2,000 x 16 index, writes it to disk, and returns the in-memory
// copy for comparison.
IvfIndex WriteIndex(const std::filesystem::path& path) {
  VectorTable table(VectorGenerator(16, 2000));
  auto clusters = KMeans({.num_clusters = 20}).fit(table);
  IvfIndex index(std::move(clusters), std::move(table));
  IO::Write(path, index.serialize());
  return index;
}

void TestOpenMapsVectors() {
  const auto path = TempDir() / "service.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 4});
  CHECK(service.vectors_mapped());
  CHECK(service.dims() == 16);
  CHECK(service.num_vectors() == 2000);
  CHECK(service.num_lists() == 20);
  CHECK(service.nprobe() == 4);
}

void TestSearchReturnsIdsMatchingTheIndex() {
  const auto path = TempDir() / "service_search.bin";
  const IvfIndex reference = WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 4});

  const VectorTable queries(VectorGenerator(16, 10, 5));
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const auto ids = service.Search(queries.row(q), 10);
    const auto expected = reference.search(queries.row(q), 4, 10);
    CHECK(ids.size() == expected.size());
    for (std::size_t r = 0; r < ids.size(); ++r) {
      CHECK(ids[r] == expected[r].id);
    }
  }
}

void TestGetVectorsReturnsRowsInOrder() {
  const auto path = TempDir() / "service_vectors.bin";
  const IvfIndex reference = WriteIndex(path);
  const QueryService service = QueryService::Open(path);

  const std::vector<VectorId> ids = {1999, 0, 7, 7};
  const auto vectors = service.GetVectors(ids);
  CHECK(vectors.size() == ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto row = reference.vectors().row(ids[i]);
    CHECK(vectors[i] == std::vector<std::float32_t>(row.begin(), row.end()));
  }
  CHECK(service.GetVectors(std::vector<VectorId>{}).empty());
}

// Each request gets a fresh shuffle, yet the answers never change.
void TestSearchIsStableAcrossShuffles() {
  const auto path = TempDir() / "service_stable.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 4});
  const std::vector<std::float32_t> query(16, 0.3F32);
  const auto first = service.Search(query, 10);
  for (int i = 0; i < 20; ++i) {
    CHECK(service.Search(query, 10) == first);
  }
}

void TestNprobeClampedToListCount() {
  const auto path = TempDir() / "service_clamp.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 1000});
  CHECK(service.nprobe() == 20);
}

void TestErrors() {
  const auto path = TempDir() / "service_errors.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path);

  const std::vector<std::float32_t> wrong_dims(3, 0.0F32);
  CHECK(Throws<std::invalid_argument>([&] { (void)service.Search(wrong_dims, 5); }));
  const std::vector<std::float32_t> query(16, 0.5F32);
  CHECK(Throws<std::invalid_argument>([&] { (void)service.Search(query, 0); }));
  CHECK(Throws<std::out_of_range>(
      [&] { (void)service.GetVectors(std::vector<VectorId>{2000}); }));

  CHECK(Throws<std::invalid_argument>(
      [&] { (void)QueryService::Open(path, {.nprobe = 0}); }));
  CHECK(Throws<std::runtime_error>(
      [] { (void)QueryService::Open(TempDir() / "missing.bin"); }));

  const auto junk = TempDir() / "junk.bin";
  IO::Write(junk, std::vector<std::uint8_t>(64, 0xAB));
  CHECK(Throws<std::invalid_argument>([&] { (void)QueryService::Open(junk); }));
}

}  // namespace

int main() {
  TestOpenMapsVectors();
  TestSearchReturnsIdsMatchingTheIndex();
  TestGetVectorsReturnsRowsInOrder();
  TestSearchIsStableAcrossShuffles();
  TestNprobeClampedToListCount();
  TestErrors();
  std::puts("query_service_test: all checks passed");
  return 0;
}
