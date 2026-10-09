// SPDX-License-Identifier: Apache-2.0
#include "src/ivf/ivf_index.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/algo/kmeans.hpp"
#include "src/data/cluster.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"
#include "src/io/read_io.hpp"
#include "src/io/write_io.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::algo::KMeans;
using caracal::data::Cluster;
using caracal::data::VectorGenerator;
using caracal::data::VectorId;
using caracal::data::VectorTable;
using caracal::io::ReadIO;
using caracal::io::WriteIO;
using caracal::ivf::IvfIndex;
using caracal::ivf::Neighbor;
using Bytes = std::vector<std::uint8_t>;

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

// Five 2-D vectors in three hand-built lists. Members are deliberately not in
// ID order, to check the vectors block stays in plain ID order anyway:
//   list 0, centroid (0, 0):  IDs 1 (1, 0), 0 (0, 0)
//   list 1, centroid (10, 0): ID 2 (10, 0)
//   list 2, centroid (0, 10): IDs 4 (0, 11), 3 (0, 10)
VectorTable SmallTable() {
  return VectorTable(2, {0.0F32, 0.0F32, 1.0F32, 0.0F32, 10.0F32, 0.0F32,
                         0.0F32, 10.0F32, 0.0F32, 11.0F32});
}

std::vector<Cluster> SmallClusters() {
  std::vector<Cluster> clusters;
  clusters.emplace_back(std::vector<std::float32_t>{0.0F32, 0.0F32},
                        std::vector<VectorId>{1, 0});
  clusters.emplace_back(std::vector<std::float32_t>{10.0F32, 0.0F32},
                        std::vector<VectorId>{2});
  clusters.emplace_back(std::vector<std::float32_t>{0.0F32, 10.0F32},
                        std::vector<VectorId>{4, 3});
  return clusters;
}

IvfIndex SmallIndex() { return IvfIndex(SmallClusters(), SmallTable()); }

// 4-byte word `word` of a serialized index, as uint32 or float32.
std::uint32_t U32At(const Bytes& bytes, std::size_t word) {
  std::uint32_t v;
  std::memcpy(&v, bytes.data() + word * 4, 4);
  return v;
}
std::float32_t F32At(const Bytes& bytes, std::size_t word) {
  std::float32_t v;
  std::memcpy(&v, bytes.data() + word * 4, 4);
  return v;
}
void SetU32(Bytes& bytes, std::size_t word, std::uint32_t v) {
  std::memcpy(bytes.data() + word * 4, &v, 4);
}

std::vector<Neighbor> BruteForce(const VectorTable& table,
                                 std::span<const std::float32_t> query,
                                 std::size_t k) {
  std::vector<Neighbor> all;
  all.reserve(table.size());
  for (std::size_t i = 0; i < table.size(); ++i) {
    all.push_back({static_cast<VectorId>(i), table.l2_squared(i, query)});
  }
  std::partial_sort(all.begin(), all.begin() + k, all.end(),
                    [](const Neighbor& a, const Neighbor& b) {
                      return a.distance != b.distance ? a.distance < b.distance
                                                      : a.id < b.id;
                    });
  all.resize(k);
  return all;
}

bool SameResults(const std::vector<Neighbor>& a,
                 const std::vector<Neighbor>& b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].id != b[i].id || a[i].distance != b[i].distance) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------- index API

void TestShapeAndLists() {
  const IvfIndex index = SmallIndex();
  CHECK(index.num_lists() == 3);
  CHECK(index.dims() == 2);
  CHECK(index.num_vectors() == 5);
  CHECK(index.list_size(2) == 2);
  CHECK(index.list(2)[1] == 3);
  CHECK(index.centroid(1)[0] == 10.0F32);
  CHECK(index.vectors().row(4)[1] == 11.0F32);
  CHECK(Throws<std::out_of_range>([&] { (void)index.list(3); }));
  CHECK(Throws<std::out_of_range>([&] { (void)index.centroid(3); }));
}

void TestProbeOrder() {
  const IvfIndex index = SmallIndex();
  const std::vector<std::float32_t> query = {9.0F32, 0.0F32};
  const auto lists = index.probe(query, 3);
  CHECK(lists.size() == 3);
  CHECK(lists[0] == 1);  // (10, 0) is nearest
  CHECK(lists[1] == 0);  // then (0, 0)
  CHECK(lists[2] == 2);

  CHECK(Throws<std::invalid_argument>([&] { (void)index.probe(query, 0); }));
  CHECK(Throws<std::invalid_argument>([&] { (void)index.probe(query, 4); }));
  const std::vector<std::float32_t> wrong = {1.0F32};
  CHECK(Throws<std::invalid_argument>([&] { (void)index.probe(wrong, 1); }));
}

void TestCentroidDistances() {
  const IvfIndex index = SmallIndex();
  const std::vector<std::float32_t> query = {9.0F32, 0.0F32};
  const auto dists = index.centroid_distances(query);
  CHECK(dists.size() == 3);
  CHECK(dists[0].list_id == 0 && dists[0].distance == 81.0F32);   // (0, 0)
  CHECK(dists[1].list_id == 1 && dists[1].distance == 1.0F32);    // (10, 0)
  CHECK(dists[2].list_id == 2 && dists[2].distance == 181.0F32);  // (0, 10)
  const std::vector<std::float32_t> wrong = {1.0F32};
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)index.centroid_distances(wrong); }));
}

void TestSearchScansOnlyProbedLists() {
  const IvfIndex index = SmallIndex();
  const std::vector<std::float32_t> query = {1.0F32, 9.0F32};

  // nprobe = 1 scans only list 2 (centroid (0, 10)).
  const auto one = index.search(query, 1, 5);
  CHECK(one.size() == 2);  // the list holds only 2 vectors
  CHECK(one[0].id == 3);   // (0, 10): distance 1 + 1 = 2
  CHECK(one[0].distance == 2.0F32);
  CHECK(one[1].id == 4);  // (0, 11): distance 1 + 4 = 5

  // nprobe = 3 scans everything; k = 3 keeps the three nearest.
  const auto all = index.search(query, 3, 3);
  CHECK(all.size() == 3);
  CHECK(all[0].id == 3);
  CHECK(all[1].id == 4);
  CHECK(all[2].id == 1);  // (1, 0): distance 0 + 81 = 81, beats (0, 0) = 82

  CHECK(
      Throws<std::invalid_argument>([&] { (void)index.search(query, 1, 0); }));
}

void TestRejectsBadClusters() {
  CHECK(Throws<std::invalid_argument>(
      [] { IvfIndex(std::vector<Cluster>{}, SmallTable()); }));

  // Centroid dimension differs from the vectors'.
  CHECK(Throws<std::invalid_argument>([] {
    std::vector<Cluster> clusters;
    clusters.emplace_back(std::vector<std::float32_t>{0.0F32},
                          std::vector<VectorId>{0, 1, 2, 3, 4});
    IvfIndex index(std::move(clusters), SmallTable());
  }));

  // An ID in two lists.
  CHECK(Throws<std::invalid_argument>([] {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {2, 0});
    IvfIndex index(std::move(clusters), SmallTable());
  }));

  // A vector in no list.
  CHECK(Throws<std::invalid_argument>([] {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {});
    IvfIndex index(std::move(clusters), SmallTable());
  }));

  // An ID past the last row.
  CHECK(Throws<std::invalid_argument>([] {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {2, 5});
    IvfIndex index(std::move(clusters), SmallTable());
  }));
}

// With every list probed, IVF search must equal brute-force exact search.
void TestFullProbeMatchesBruteForce() {
  VectorTable table(VectorGenerator(16, 2000));
  auto clusters = KMeans({.num_clusters = 20}).fit(table);
  const IvfIndex index(std::move(clusters), std::move(table));
  CHECK(index.num_vectors() == 2000);

  const VectorTable queries(VectorGenerator(16, 25, 99));
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const auto query = queries.row(q);
    CHECK(SameResults(index.search(query, index.num_lists(), 10),
                      BruteForce(index.vectors(), query, 10)));
  }
}

// ------------------------------------------------------------ serialization

void TestSerializedLayoutIsExact() {
  const Bytes bytes = SmallIndex().serialize();
  // 3 header + 3*2 centroids + 3 sizes + 5 IDs + 5*2 vectors = 27 words.
  CHECK(bytes.size() == 27 * 4);

  CHECK(U32At(bytes, 0) == 3);  // NC
  CHECK(U32At(bytes, 1) == 5);  // N
  CHECK(U32At(bytes, 2) == 2);  // D

  const std::float32_t centroids[] = {0, 0, 10, 0, 0, 10};
  for (std::size_t w = 0; w < 6; ++w) {
    CHECK(F32At(bytes, 3 + w) == centroids[w]);
  }

  CHECK(U32At(bytes, 9) == 2);   // n_0
  CHECK(U32At(bytes, 10) == 1);  // n_1
  CHECK(U32At(bytes, 11) == 2);  // n_2

  const std::uint32_t ids[] = {1, 0, 2, 4, 3};
  for (std::size_t w = 0; w < 5; ++w) {
    CHECK(U32At(bytes, 12 + w) == ids[w]);
  }

  // Vectors are in plain ID order 0..4, not list order.
  const std::float32_t vectors[] = {0, 0, 1, 0, 10, 0, 0, 10, 0, 11};
  for (std::size_t w = 0; w < 10; ++w) {
    CHECK(F32At(bytes, 17 + w) == vectors[w]);
  }
}

void TestRoundTrip() {
  const IvfIndex original = SmallIndex();
  const Bytes bytes = original.serialize();
  const IvfIndex loaded(bytes);

  CHECK(loaded.num_lists() == original.num_lists());
  CHECK(loaded.num_vectors() == original.num_vectors());
  CHECK(loaded.dims() == original.dims());
  for (std::size_t j = 0; j < loaded.num_lists(); ++j) {
    CHECK(std::ranges::equal(loaded.list(j), original.list(j)));
    CHECK(std::ranges::equal(loaded.centroid(j), original.centroid(j)));
  }
  // Each vector is back at row = its ID.
  for (std::size_t i = 0; i < loaded.num_vectors(); ++i) {
    CHECK(
        std::ranges::equal(loaded.vectors().row(i), original.vectors().row(i)));
  }
  CHECK(loaded.serialize() == bytes);
}

// FromMapped copies the metadata but reads the vectors in place.
void TestFromMappedBorrowsVectors() {
  auto image = std::make_shared<const Bytes>(SmallIndex().serialize());
  const std::uint8_t* begin = image->data();
  const std::uint8_t* end = begin + image->size();

  const IvfIndex index = IvfIndex::FromMapped(*image, image);
  CHECK(index.vectors().borrowed());
  for (std::size_t i = 0; i < index.num_vectors(); ++i) {
    const auto* row =
        reinterpret_cast<const std::uint8_t*>(index.vectors().row(i).data());
    CHECK(row >= begin && row < end);  // points into the image
  }
  // The vectors block is the image's last N*D floats: row 0 starts there.
  CHECK(reinterpret_cast<const std::uint8_t*>(index.vectors().row(0).data()) ==
        end - 5 * 2 * 4);
  // Metadata is a copy, not a view.
  const auto* centroid =
      reinterpret_cast<const std::uint8_t*>(index.centroid(0).data());
  CHECK(centroid < begin || centroid >= end);

  // Same answers as the fully copied index, and the index keeps the image
  // alive after the caller drops it.
  const IvfIndex copied(*image);
  const std::vector<std::float32_t> query = {1.0F32, 9.0F32};
  image.reset();
  CHECK(SameResults(index.search(query, 3, 5), copied.search(query, 3, 5)));
  CHECK(index.serialize() == copied.serialize());

  CHECK(Throws<std::invalid_argument>([&] {
    const Bytes bytes = copied.serialize();
    (void)IvfIndex::FromMapped(bytes, nullptr);
  }));
}

void TestRejectsMalformedBytes() {
  const Bytes good = SmallIndex().serialize();
  const auto rejects = [](Bytes bytes) {
    return Throws<std::invalid_argument>([&] { IvfIndex index(bytes); });
  };

  CHECK(rejects(Bytes{}));
  CHECK(rejects(Bytes(good.begin(), good.end() - 1)));  // truncated

  Bytes longer = good;
  longer.push_back(0);
  CHECK(rejects(longer));  // trailing byte

  Bytes zero_nc = good;
  SetU32(zero_nc, 0, 0);
  CHECK(rejects(zero_nc));

  Bytes wrong_n = good;
  SetU32(wrong_n, 1, 6);
  CHECK(rejects(wrong_n));  // header no longer matches the length

  Bytes bad_sizes = good;
  SetU32(bad_sizes, 9, 3);  // sizes now sum to 6, not 5
  CHECK(rejects(bad_sizes));

  Bytes id_out_of_range = good;
  SetU32(id_out_of_range, 12, 99);
  CHECK(rejects(id_out_of_range));

  Bytes duplicate_id = good;
  SetU32(duplicate_id, 13, 1);  // list 0 becomes {1, 1}; ID 0 vanishes
  CHECK(rejects(duplicate_id));
}

// ---------------------------------------------------------- end to end, 100k

// 100,000 x 128 -> k-means (M = 316) -> IVF -> serialize -> disk -> read ->
// rebuild. The rebuilt index must answer every query exactly as the original.
void TestHundredThousandVectorPipeline() {
  using Clock = std::chrono::steady_clock;
  const auto secs = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };

  VectorTable table(VectorGenerator(128, 100'000));
  auto clusters =
      KMeans({.num_clusters = 316, .max_iterations = 10}).fit(table);
  const IvfIndex index(std::move(clusters), std::move(table));
  CHECK(index.num_lists() == 316);
  CHECK(index.num_vectors() == 100'000);

  // Recall@10 against brute force, on unstructured random data.
  const VectorTable queries(VectorGenerator(128, 20, 7));
  const std::size_t k = 10;
  for (const std::size_t nprobe : {1UL, 8UL, 32UL, 316UL}) {
    std::size_t hits = 0;
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto query = queries.row(q);
      const auto truth = BruteForce(index.vectors(), query, k);
      const auto got = index.search(query, nprobe, k);
      for (const Neighbor& t : truth) {
        hits += std::ranges::any_of(
            got, [&](const Neighbor& g) { return g.id == t.id; });
      }
    }
    std::printf("nprobe=%3zu  recall@10=%.3f\n", nprobe,
                static_cast<double>(hits) / static_cast<double>(20 * k));
    if (nprobe == index.num_lists()) {
      CHECK(hits == 20 * k);  // full probe is exact
    }
  }

  // Serialize and check the size against the layout.
  auto t0 = Clock::now();
  const Bytes bytes = index.serialize();
  auto t1 = Clock::now();
  const std::size_t words = 3 + 316 * 128 + 316 + 100'000 + 100'000 * 128;
  CHECK(bytes.size() == words * 4);

  // Disk round trip.
  const auto path = TempDir() / "ivf_100k.bin";
  WriteIO::Write(path, bytes);
  auto t2 = Clock::now();
  const ReadIO read_io(path);
  const Bytes read_back(read_io.bytes().begin(), read_io.bytes().end());
  auto t3 = Clock::now();
  CHECK(read_back == bytes);

  const IvfIndex loaded(read_back);
  auto t4 = Clock::now();
  std::printf(
      "file %.1f MB | serialize %.3f s, write %.3f s, read %.3f s, "
      "rebuild %.3f s\n",
      static_cast<double>(bytes.size()) / 1e6, secs(t0, t1), secs(t1, t2),
      secs(t2, t3), secs(t3, t4));

  for (std::size_t q = 0; q < queries.size(); ++q) {
    CHECK(SameResults(loaded.search(queries.row(q), 8, k),
                      index.search(queries.row(q), 8, k)));
  }
  CHECK(loaded.serialize() == bytes);
}

}  // namespace

int main() {
  TestShapeAndLists();
  TestProbeOrder();
  TestCentroidDistances();
  TestSearchScansOnlyProbedLists();
  TestRejectsBadClusters();
  TestFullProbeMatchesBruteForce();
  TestSerializedLayoutIsExact();
  TestRoundTrip();
  TestFromMappedBorrowsVectors();
  TestRejectsMalformedBytes();
  TestHundredThousandVectorPipeline();
  std::puts("ivf_index_test: all checks passed");
  return 0;
}
