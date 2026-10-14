#include "src/server/index/index.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "seal/seal.h"
#include "src/common/he/bfv.hpp"
#include "src/common/io/read_io.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/pir/pir_params.hpp"
#include "src/common/util/distance.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/query/query.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::io::ReadIO;
using caracal::common::io::WriteIO;
using caracal::common::util::UniformTable;
using caracal::server::index::Cluster;
using caracal::server::index::Corpus;
using caracal::server::index::Index;
using caracal::server::index::KMeans;
using caracal::server::index::Neighbor;
using caracal::server::index::PirDatabase;
using caracal::server::index::PirEncoder;
using Bytes = std::vector<std::uint8_t>;

// The one validation step every query passes through (src/server/query).
template <typename Shaped>
caracal::server::query::Query Valid(const Shaped& x,
                                    std::span<const std::float32_t> query,
                                    std::size_t nprobe, std::size_t k = 1) {
  return caracal::server::query::ValidateQuery(x.shape(), query, nprobe, k);
}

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
// ID order, to check the vectors block follows the lists, not the IDs:
//   list 0, centroid (0, 0):  IDs 1 (1, 0), 0 (0, 0)
//   list 1, centroid (10, 0): ID 2 (10, 0)
//   list 2, centroid (0, 10): IDs 4 (0, 11), 3 (0, 10)
std::span<const std::float32_t> SmallValues() {
  static const std::vector<std::float32_t> values = {
      0.0F32, 0.0F32, 1.0F32,  0.0F32, 10.0F32,
      0.0F32, 0.0F32, 10.0F32, 0.0F32, 11.0F32};
  return values;
}

Corpus SmallTable() { return Corpus::CreateTemp(2, SmallValues()); }

std::vector<Cluster> SmallClusters() {
  std::vector<Cluster> clusters;
  clusters.emplace_back(std::vector<std::float32_t>{0.0F32, 0.0F32},
                        std::vector<std::uint32_t>{1, 0});
  clusters.emplace_back(std::vector<std::float32_t>{10.0F32, 0.0F32},
                        std::vector<std::uint32_t>{2});
  clusters.emplace_back(std::vector<std::float32_t>{0.0F32, 10.0F32},
                        std::vector<std::uint32_t>{4, 3});
  return clusters;
}

// Writes `bytes` to a fresh file under the test temp dir (a live mapping must
// never see its file rewritten) and returns its path.
std::filesystem::path WriteBytes(const Bytes& bytes) {
  static int next = 0;
  const auto path = TempDir() / ("index_" + std::to_string(next++) + ".bin");
  {
    WriteIO out(path);
    out.Write(bytes);
    out.Close();
  }
  return path;
}

// The bytes WriteIndex puts in a file, read back.
Bytes SerializeBytes(std::span<const Cluster> clusters, const Corpus& table) {
  static int next = 0;
  const auto path = TempDir() / ("written_" + std::to_string(next++) + ".bin");
  caracal::server::index::WriteIndex(path, clusters, table);
  const ReadIO file(path, caracal::common::io::ReadMode::kCopy);
  return Bytes(file.bytes().begin(), file.bytes().end());
}

Bytes SmallBytes() { return SerializeBytes(SmallClusters(), SmallTable()); }

Index SmallIndex() { return Index(WriteBytes(SmallBytes())); }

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
// The uint64 at byte `offset`.
std::uint64_t U64At(const Bytes& bytes, std::size_t offset) {
  std::uint64_t v;
  std::memcpy(&v, bytes.data() + offset, 8);
  return v;
}

std::vector<Neighbor> BruteForce(const Index& index,
                                 std::span<const std::float32_t> query,
                                 std::size_t k) {
  std::vector<Neighbor> all;
  all.reserve(index.num_vectors());
  for (std::size_t i = 0; i < index.num_vectors(); ++i) {
    all.push_back(
        {static_cast<std::uint32_t>(i),
         caracal::common::util::L2Squared(index.corpus().vector(i), query)});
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
  const Index index = SmallIndex();
  CHECK(index.num_lists() == 3);
  CHECK(index.dims() == 2);
  CHECK(index.num_vectors() == 5);
  CHECK(index.list_size(2) == 2);
  CHECK(index.list(2)[1] == 3);
  CHECK(index.centroid(1)[0] == 10.0F32);
  CHECK(index.corpus().vector(4)[1] == 11.0F32);
  CHECK(index.corpus().size() == 5);
  CHECK(Throws<std::out_of_range>([&] { (void)index.corpus().vector(5); }));
  CHECK(Throws<std::out_of_range>([&] { (void)index.list(3); }));
  CHECK(Throws<std::out_of_range>([&] { (void)index.centroid(3); }));
}

void TestProbeOrder() {
  const Index index = SmallIndex();
  const std::vector<std::float32_t> query = {9.0F32, 0.0F32};
  const auto lists = index.probe(Valid(index, query, 3));
  CHECK(lists.size() == 3);
  CHECK(lists[0] == 1);  // (10, 0) is nearest
  CHECK(lists[1] == 0);  // then (0, 0)
  CHECK(lists[2] == 2);
}

void TestCentroidDistances() {
  const Index index = SmallIndex();
  const std::vector<std::float32_t> query = {9.0F32, 0.0F32};
  const auto dists = index.centroid_distances(Valid(index, query, 1));
  CHECK(dists.size() == 3);
  CHECK(dists[0] == 81.0F32);   // (0, 0)
  CHECK(dists[1] == 1.0F32);    // (10, 0)
  CHECK(dists[2] == 181.0F32);  // (0, 10)
}

void TestSearchScansOnlyProbedLists() {
  const Index index = SmallIndex();
  const std::vector<std::float32_t> query = {1.0F32, 9.0F32};

  // nprobe = 1 scans only list 2 (centroid (0, 10)).
  const auto one = index.search(Valid(index, query, 1, 5));
  CHECK(one.size() == 2);  // the list holds only 2 vectors
  CHECK(one[0].id == 3);   // (0, 10): distance 1 + 1 = 2
  CHECK(one[0].distance == 2.0F32);
  CHECK(one[1].id == 4);  // (0, 11): distance 1 + 4 = 5

  // nprobe = 3 scans everything; k = 3 keeps the three nearest.
  const auto all = index.search(Valid(index, query, 3, 3));
  CHECK(all.size() == 3);
  CHECK(all[0].id == 3);
  CHECK(all[1].id == 4);
  CHECK(all[2].id == 1);  // (1, 0): distance 0 + 81 = 81, beats (0, 0) = 82
}

void TestRejectsBadClusters() {
  const auto rejects = [](std::vector<Cluster> clusters) {
    return Throws<std::invalid_argument>(
        [&] { (void)SerializeBytes(clusters, SmallTable()); });
  };
  CHECK(rejects({}));

  // Centroid dimension differs from the vectors'.
  {
    std::vector<Cluster> clusters;
    clusters.emplace_back(std::vector<std::float32_t>{0.0F32},
                          std::vector<std::uint32_t>{0, 1, 2, 3, 4});
    CHECK(rejects(std::move(clusters)));
  }

  // An ID in two lists.
  {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {2, 0});
    CHECK(rejects(std::move(clusters)));
  }

  // A vector in no list.
  {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {});
    CHECK(rejects(std::move(clusters)));
  }

  // An ID past the last row.
  {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {2, 5});
    CHECK(rejects(std::move(clusters)));
  }
}

// With every list probed, IVF search must equal brute-force exact search.
void TestFullProbeMatchesBruteForce() {
  const auto table_values = UniformTable(16, 2000);
  const Corpus table = Corpus::CreateTemp(16, table_values);
  const Index index(WriteBytes(
      SerializeBytes(KMeans({.num_clusters = 20}).fit(table), table)));
  CHECK(index.num_vectors() == 2000);

  const auto queries_values = UniformTable(16, 25, 99);

  const Corpus queries = Corpus::CreateTemp(16, queries_values);
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const auto query = queries.vector(q);
    CHECK(SameResults(index.search(Valid(index, query, index.num_lists(), 10)),
                      BruteForce(index, query, 10)));
  }
}

// ------------------------------------------------------------ serialization

void TestSerializedLayoutIsExact() {
  const Bytes bytes = SmallBytes();
  // 3 header + 3*2 centroids + 3 sizes + 5 IDs = 17 words. Then the PIR
  // database: 3 header words and 2 moduli, zeros up to byte 4096, and 3 lists
  // x 1 slice x 2 primes x 4096 words. Then 5*2 vectors.
  constexpr std::size_t kWordsAt = 4096;
  constexpr std::size_t kVectorsAt = kWordsAt + 3 * 2 * 4096 * 8;
  CHECK(bytes.size() == kVectorsAt + 10 * 4);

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

  CHECK(U32At(bytes, 17) == 16);    // E: 2 points x (2 + 6) values
  CHECK(U32At(bytes, 18) == 4096);  // NP
  CHECK(U32At(bytes, 19) == 2);     // L
  const std::vector<std::uint64_t> moduli = PirEncoder().moduli();
  CHECK(moduli.size() == 2);
  CHECK(U64At(bytes, 80) == moduli[0]);
  CHECK(U64At(bytes, 88) == moduli[1]);
  CHECK(std::all_of(bytes.begin() + 96, bytes.begin() + kWordsAt,
                    [](std::uint8_t b) { return b == 0; }));

  // Vectors follow the IDs above (1, 0, 2, 4, 3), not plain ID order.
  const std::float32_t vectors[] = {1, 0, 0, 0, 10, 0, 0, 11, 0, 10};
  for (std::size_t w = 0; w < 10; ++w) {
    CHECK(F32At(bytes, kVectorsAt / 4 + w) == vectors[w]);
  }
}

// The PIR database in the file is what the server used to build in memory at
// startup: every list packed in list order, each slice a seal::Plaintext
// after transform_to_ntt_inplace.
void TestPirDatabaseIsThePackedLists() {
  const auto clusters = SmallClusters();
  const Corpus table = SmallTable();
  const Index index(WriteBytes(SerializeBytes(clusters, table)));
  const PirDatabase* db = index.pir_database();
  CHECK(db != nullptr);
  CHECK(db->params().num_elements == 3);
  CHECK(db->params().element_coeffs == 16);

  const std::vector<std::uint32_t> packed =
      caracal::server::index::PackLists(clusters, table);
  CHECK(packed.size() == 3 * 16);
  const seal::SEALContext context = caracal::common::he::MakeBfvContext(
      caracal::common::pir::PirHeParams()[0]);
  const seal::Evaluator evaluator(context);
  for (std::size_t e = 0; e < 3; ++e) {
    seal::Plaintext pt(4096);
    for (std::size_t i = 0; i < 16; ++i) {
      pt[i] = packed[e * 16 + i];
    }
    evaluator.transform_to_ntt_inplace(pt, context.first_parms_id());
    const auto slice = db->slice(e, 0);
    CHECK(pt.coeff_count() == slice.size());
    CHECK(std::equal(slice.begin(), slice.end(), pt.data()));
  }

  // The padding list batch PIR serves for empty buckets: 2 points, each
  // padded byte 4b + 1 of zero coordinates, ID 0xFFFFFF and the largest
  // norm, 2 * 255^2 = 0x01FC02.
  const PirDatabase* padding = index.pir_padding();
  CHECK(padding != nullptr);
  CHECK(padding->params().num_elements == 1);
  CHECK(padding->params().element_coeffs == 16);
  const std::uint32_t point[] = {1, 1, 0x3FD, 0x3FD, 0x3FD, 5, 0x3F1, 9};
  seal::Plaintext pt(4096);
  for (std::size_t i = 0; i < 16; ++i) {
    pt[i] = point[i % 8];
  }
  evaluator.transform_to_ntt_inplace(pt, context.first_parms_id());
  const auto slice = padding->slice(0, 0);
  CHECK(std::equal(slice.begin(), slice.end(), pt.data()));
}

// 259 dims: squared norms no longer fit in 3 bytes, so the index has no PIR
// database (private search is off) but serves plaintext searches.
void TestWideIndexHasNoPirDatabase() {
  const auto values = UniformTable(259, 4, 5);
  const Corpus table = Corpus::CreateTemp(259, values);
  std::vector<Cluster> clusters;
  clusters.emplace_back(std::vector<std::float32_t>(259, 0.25F32),
                        std::vector<std::uint32_t>{0, 1});
  clusters.emplace_back(std::vector<std::float32_t>(259, 0.75F32),
                        std::vector<std::uint32_t>{2, 3});
  const Bytes bytes = SerializeBytes(clusters, table);
  // 3 header + 2*259 centroids + 2 sizes + 4 IDs + 3 PIR header words (all
  // 0) + 4*259 vectors.
  CHECK(bytes.size() == (3 + 2 * 259 + 2 + 4 + 3 + 4 * 259) * 4);
  CHECK(U32At(bytes, 3 + 2 * 259 + 2 + 4) == 0);  // E

  const Index index(WriteBytes(bytes));
  CHECK(index.pir_database() == nullptr);
  CHECK(index.pir_padding() == nullptr);
  const auto nearest = index.search(Valid(index, table.vector(2), 2, 1));
  CHECK(nearest.size() == 1 && nearest[0].id == 2);
}

// What WriteIndex wrote is what Index reads back: lists, centroids and
// every vector at row = its ID.
void TestRoundTrip() {
  const auto clusters = SmallClusters();
  const Corpus table = SmallTable();
  const Index loaded(WriteBytes(SerializeBytes(clusters, table)));

  CHECK(loaded.num_lists() == clusters.size());
  CHECK(loaded.num_vectors() == table.size());
  CHECK(loaded.dims() == table.dims());
  for (std::size_t j = 0; j < loaded.num_lists(); ++j) {
    CHECK(std::ranges::equal(loaded.list(j), clusters[j].members()));
    CHECK(std::ranges::equal(loaded.centroid(j), clusters[j].centroid()));
  }
  for (std::size_t i = 0; i < loaded.num_vectors(); ++i) {
    CHECK(std::ranges::equal(loaded.corpus().vector(i), table.vector(i)));
  }
}

// The index maps its file, and its corpus views the mapping in place.
void TestVectorsViewTheMapping() {
  const auto path = TempDir() / "index_small.bin";
  caracal::server::index::WriteIndex(path, SmallClusters(), SmallTable());
  const Index index(path);

  // Each list's vectors are one contiguous run, in list order, and together
  // they are the file's tail (the vectors block is written last).
  const std::size_t dims = index.dims();
  const std::size_t vector_bytes = dims * sizeof(float);
  const ReadIO file(path, caracal::common::io::ReadMode::kMap);
  const std::uint8_t* block =
      file.bytes().data() + file.size() - index.num_vectors() * vector_bytes;
  std::size_t position = 0;
  for (std::size_t j = 0; j < index.num_lists(); ++j) {
    const auto members = index.list(j);
    for (std::size_t m = 0; m < members.size(); ++m, ++position) {
      CHECK(index.corpus().vector(members[m]).data() ==
            index.corpus().vector(members[0]).data() + m * dims);
      CHECK(std::memcmp(block + position * vector_bytes,
                        index.corpus().vector(members[m]).data(),
                        vector_bytes) == 0);
    }
  }

  CHECK(Throws<std::runtime_error>(
      [&] { Index missing(TempDir() / "index_missing.bin"); }));
  const auto bad = WriteBytes(Bytes{1, 2, 3});
  CHECK(Throws<std::invalid_argument>([&] { Index broken(bad); }));
}

void TestRejectsMalformedBytes() {
  const Bytes good = SmallBytes();
  const auto rejects = [](Bytes bytes) {
    return Throws<std::invalid_argument>(
        [&] { Index index(WriteBytes(bytes)); });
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

  Bytes other_moduli = good;  // built for other PIR parameters
  other_moduli[80] ^= 1;
  CHECK(rejects(other_moduli));

  Bytes other_degree = good;
  SetU32(other_degree, 18, 2048);  // also no longer matches the length
  CHECK(rejects(other_degree));

  Bytes two_slices = good;
  SetU32(two_slices, 17, 4097);  // E needs 2 slices per list now
  CHECK(rejects(two_slices));

  Bytes no_pir = good;
  SetU32(no_pir, 17, 0);  // E = 0 needs NP = L = 0
  CHECK(rejects(no_pir));

  Bytes many_moduli = good;
  SetU32(many_moduli, 19, 1000);
  CHECK(rejects(many_moduli));
}

// ---------------------------------------------------------- end to end, 100k

// 100,000 x 128 -> k-means (M = 316) -> IVF -> serialize -> disk -> map. With
// every list probed the mapped index must equal brute force; smaller nprobe
// reports recall.
void TestHundredThousandVectorPipeline() {
  using Clock = std::chrono::steady_clock;
  const auto secs = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };

  const auto table_values = UniformTable(128, 100'000);

  const Corpus table = Corpus::CreateTemp(128, table_values);
  auto clusters =
      KMeans({.num_clusters = 316, .max_iterations = 10}).fit(table);

  auto t0 = Clock::now();
  const Bytes bytes = SerializeBytes(clusters, table);
  auto t1 = Clock::now();
  std::size_t longest = 0;
  for (const Cluster& cluster : clusters) {
    longest = std::max(longest, cluster.size());
  }
  const std::size_t slices = (longest * (128 + 6) + 4095) / 4096;
  const std::size_t head = (3 + 316 * 128 + 316 + 100'000 + 3) * 4 + 2 * 8;
  const std::size_t words_at = (head + 4095) / 4096 * 4096;
  CHECK(bytes.size() ==
        words_at + 316 * slices * 2 * 4096 * 8 + 100'000 * 128 * 4);

  const auto path = TempDir() / "index_100k.bin";
  {
    WriteIO out(path);
    out.Write(bytes);
    out.Close();
  }
  auto t2 = Clock::now();
  const Index index(path);
  auto t3 = Clock::now();
  std::printf(
      "file %.1f MB | serialize %.3f s, write %.3f s, map+build %.3f s\n",
      static_cast<double>(bytes.size()) / 1e6, secs(t0, t1), secs(t1, t2),
      secs(t2, t3));
  CHECK(index.num_lists() == 316);
  CHECK(index.num_vectors() == 100'000);

  // Recall@10 against brute force, on unstructured random data.
  const auto queries_values = UniformTable(128, 20, 7);
  const Corpus queries = Corpus::CreateTemp(128, queries_values);
  const std::size_t k = 10;
  for (const std::size_t nprobe : {1UL, 8UL, 32UL, 316UL}) {
    std::size_t hits = 0;
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto query = queries.vector(q);
      const auto truth = BruteForce(index, query, k);
      const auto got = index.search(Valid(index, query, nprobe, k));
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
  TestPirDatabaseIsThePackedLists();
  TestWideIndexHasNoPirDatabase();
  TestRoundTrip();
  TestVectorsViewTheMapping();
  TestRejectsMalformedBytes();
  TestHundredThousandVectorPipeline();
  std::puts("index_test: all checks passed");
  return 0;
}
