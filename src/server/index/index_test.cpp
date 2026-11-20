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
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "seal/seal.h"
#include "src/common/he/bfv.hpp"
#include "src/common/io/read_io.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/pir/pir_params.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/common/util/distance.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/list_buckets.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/testing/index_contents.hpp"
#include "src/server/testing/reference_search.hpp"
#include "src/server/testing/temp_corpus.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using caracal::testing::TempDir;
using caracal::testing::Throws;

using caracal::common::io::ReadIO;
using caracal::common::io::WriteIO;
using caracal::server::index::Cluster;
using caracal::server::index::Corpus;
using caracal::server::index::Index;
using caracal::server::index::KMeans;
using caracal::server::index::ListBuckets;
using caracal::server::index::PirDatabase;
using caracal::server::index::PirEncoder;
using caracal::server::testing::Neighbor;
using caracal::server::testing::ReadIndexContents;
using caracal::server::testing::ReferenceSearch;
using Bytes = std::vector<std::uint8_t>;

std::span<const std::float32_t> SmallValues() {
  static const std::vector<std::float32_t> values = {
      0.0F32, 0.0F32, 1.0F32,  0.0F32, 10.0F32,
      0.0F32, 0.0F32, 10.0F32, 0.0F32, 11.0F32};
  return values;
}

std::vector<std::uint32_t> PackLists(std::span<const Cluster> clusters,
                                     const Corpus& corpus) {
  const auto quantizer = caracal::common::quant::MakeQuantizer();
  const std::size_t points = caracal::server::index::PaddedListSize(clusters);
  const std::size_t element =
      points * caracal::common::pir::PackedPointValues(corpus.dims());
  std::vector<std::uint32_t> out(clusters.size() * element);
  for (std::size_t l = 0; l < clusters.size(); ++l) {
    caracal::server::index::PackList(
        clusters[l], corpus, *quantizer, points,
        std::span(out).subspan(l * element, element));
  }
  return out;
}

Corpus SmallTable() {
  return caracal::server::testing::TempCorpus(2, SmallValues());
}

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

Bytes SerializeBytes(std::span<const Cluster> clusters,
                     const ListBuckets& buckets, const Corpus& table) {
  static int next = 0;
  const auto path = TempDir() / ("written_" + std::to_string(next++) + ".bin");
  caracal::server::index::WriteIndex(path, clusters, buckets, table,
                                     *caracal::common::quant::MakeQuantizer());
  const ReadIO file(path);
  return Bytes(file.bytes().begin(), file.bytes().end());
}

Bytes SerializeBytes(std::span<const Cluster> clusters, const Corpus& table) {
  return SerializeBytes(clusters,
                        caracal::server::index::AssignBuckets(clusters), table);
}

ListBuckets SmallBuckets() { return ListBuckets(2, {1, 0, 0}); }

Bytes SmallBytes() {
  return SerializeBytes(SmallClusters(), SmallBuckets(), SmallTable());
}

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
std::uint64_t U64At(const Bytes& bytes, std::size_t offset) {
  std::uint64_t v;
  std::memcpy(&v, bytes.data() + offset, 8);
  return v;
}

std::vector<Neighbor> BruteForce(const Corpus& corpus,
                                 std::span<const std::float32_t> query,
                                 std::size_t k) {
  std::vector<Neighbor> all;
  all.reserve(corpus.size());
  for (std::size_t i = 0; i < corpus.size(); ++i) {
    all.push_back({static_cast<std::uint32_t>(i),
                   caracal::common::util::L2Squared(corpus.vector(i), query)});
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

void TestShapeAndLists() {
  const auto path = WriteBytes(SmallBytes());
  const Index index(path);
  EXPECT(index.num_lists() == 3);
  EXPECT(index.dims() == 2);
  EXPECT(index.shape().num_vectors == 5);
  EXPECT(index.centroid(1)[0] == 10.0F32);
  const auto contents = ReadIndexContents(path);
  EXPECT(contents.clusters[2].size() == 2);
  EXPECT(contents.clusters[2].members()[1] == 3);
  EXPECT(contents.corpus.vector(4)[1] == 11.0F32);
  EXPECT(contents.corpus.size() == 5);
  EXPECT(Throws<std::out_of_range>([&] { (void)contents.corpus.vector(5); }));
  EXPECT(Throws<std::out_of_range>([&] { (void)index.centroid(3); }));
}

void TestSearchScansOnlyProbedLists() {
  const auto clusters = SmallClusters();
  const Corpus table = SmallTable();
  const std::vector<std::float32_t> query = {1.0F32, 9.0F32};

  const auto one = ReferenceSearch(clusters, table, query, 1, 5);
  EXPECT(one.size() == 2);
  EXPECT(one[0].id == 3);
  EXPECT(one[0].distance == 2.0F32);
  EXPECT(one[1].id == 4);

  const auto all = ReferenceSearch(clusters, table, query, 3, 3);
  EXPECT(all.size() == 3);
  EXPECT(all[0].id == 3);
  EXPECT(all[1].id == 4);
  EXPECT(all[2].id == 1);
}

void TestRejectsBadClusters() {
  const auto rejects = [](std::vector<Cluster> clusters) {
    return Throws<std::invalid_argument>(
        [&] { (void)SerializeBytes(clusters, SmallTable()); });
  };
  EXPECT(rejects({}));

  {
    std::vector<Cluster> clusters;
    clusters.emplace_back(std::vector<std::float32_t>{0.0F32},
                          std::vector<std::uint32_t>{0, 1, 2, 3, 4});
    EXPECT(rejects(std::move(clusters)));
  }

  {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {2, 0});
    EXPECT(rejects(std::move(clusters)));
  }

  {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {});
    EXPECT(rejects(std::move(clusters)));
  }

  {
    auto clusters = SmallClusters();
    clusters[1] = Cluster({10.0F32, 0.0F32}, {2, 5});
    EXPECT(rejects(std::move(clusters)));
  }
}

void TestFullProbeMatchesBruteForce() {
  const auto table_values = caracal::testing::UniformTable(16, 2000);
  const Corpus table = caracal::server::testing::TempCorpus(16, table_values);
  const auto clusters = KMeans({.num_clusters = 20}).fit(table);
  const Index index(WriteBytes(SerializeBytes(clusters, table)));
  EXPECT(index.shape().num_vectors == 2000);

  const auto queries_values = caracal::testing::UniformTable(16, 25, 99);

  const Corpus queries =
      caracal::server::testing::TempCorpus(16, queries_values);
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const auto query = queries.vector(q);
    EXPECT(SameResults(
        ReferenceSearch(clusters, table, query, index.num_lists(), 10),
        BruteForce(table, query, 10)));
  }
}

void TestSerializedLayoutIsExact() {
  const Bytes bytes = SmallBytes();
  constexpr std::size_t kWordsAt = 4096;
  constexpr std::size_t kVectorsAt = kWordsAt + 3 * 2 * 4096 * 8;
  EXPECT(bytes.size() == kVectorsAt + 10 * 4);

  EXPECT(U32At(bytes, 0) == 3);
  EXPECT(U32At(bytes, 1) == 5);
  EXPECT(U32At(bytes, 2) == 2);

  const std::float32_t centroids[] = {0, 0, 10, 0, 0, 10};
  for (std::size_t w = 0; w < 6; ++w) {
    EXPECT(F32At(bytes, 3 + w) == centroids[w]);
  }

  EXPECT(U32At(bytes, 9) == 2);
  EXPECT(U32At(bytes, 10) == 1);
  EXPECT(U32At(bytes, 11) == 2);

  const std::uint32_t ids[] = {1, 0, 2, 4, 3};
  for (std::size_t w = 0; w < 5; ++w) {
    EXPECT(U32At(bytes, 12 + w) == ids[w]);
  }

  EXPECT(U32At(bytes, 17) == 2);
  EXPECT(U32At(bytes, 18) == 1);
  EXPECT(U32At(bytes, 19) == 0);
  EXPECT(U32At(bytes, 20) == 0);

  EXPECT(U32At(bytes, 21) == 16);
  EXPECT(U32At(bytes, 22) == 4096);
  EXPECT(U32At(bytes, 23) == 2);
  const std::vector<std::uint64_t> moduli = PirEncoder().moduli();
  EXPECT(moduli.size() == 2);
  EXPECT(U64At(bytes, 96) == moduli[0]);
  EXPECT(U64At(bytes, 104) == moduli[1]);
  EXPECT(std::all_of(bytes.begin() + 112, bytes.begin() + kWordsAt,
                     [](std::uint8_t b) { return b == 0; }));

  const std::float32_t vectors[] = {1, 0, 0, 0, 10, 0, 0, 11, 0, 10};
  for (std::size_t w = 0; w < 10; ++w) {
    EXPECT(F32At(bytes, kVectorsAt / 4 + w) == vectors[w]);
  }
}

void TestPirDatabaseIsThePackedLists() {
  const auto clusters = SmallClusters();
  const Corpus table = SmallTable();
  const Index index(WriteBytes(SerializeBytes(clusters, table)));
  const PirDatabase* db = index.pir_database();
  EXPECT(db != nullptr);
  EXPECT(db->params().num_elements == 3);
  EXPECT(db->params().element_coeffs == 16);

  const std::vector<std::uint32_t> packed = PackLists(clusters, table);
  EXPECT(packed.size() == 3 * 16);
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
    EXPECT(pt.coeff_count() == slice.size());
    EXPECT(std::equal(slice.begin(), slice.end(), pt.data()));
  }

  const PirDatabase* padding = index.pir_padding();
  EXPECT(padding != nullptr);
  EXPECT(padding->params().num_elements == 1);
  EXPECT(padding->params().element_coeffs == 16);
  const std::uint32_t point[] = {1, 1, 0x3FD, 0x3FD, 0x3FD, 5, 0x3F1, 9};
  seal::Plaintext pt(4096);
  for (std::size_t i = 0; i < 16; ++i) {
    pt[i] = point[i % 8];
  }
  evaluator.transform_to_ntt_inplace(pt, context.first_parms_id());
  const auto slice = padding->slice(0, 0);
  EXPECT(std::equal(slice.begin(), slice.end(), pt.data()));
}

void TestWideIndexHasNoPirDatabase() {
  const auto values = caracal::testing::UniformTable(259, 4, 5);
  const Corpus table = caracal::server::testing::TempCorpus(259, values);
  std::vector<Cluster> clusters;
  clusters.emplace_back(std::vector<std::float32_t>(259, 0.25F32),
                        std::vector<std::uint32_t>{0, 1});
  clusters.emplace_back(std::vector<std::float32_t>(259, 0.75F32),
                        std::vector<std::uint32_t>{2, 3});
  const Bytes bytes = SerializeBytes(clusters, table);
  EXPECT(bytes.size() == (3 + 2 * 259 + 2 + 4 + 3 + 3 + 4 * 259) * 4);
  EXPECT(U32At(bytes, 3 + 2 * 259 + 2 + 4) == 1);
  EXPECT(U32At(bytes, 3 + 2 * 259 + 2 + 4 + 3) == 0);

  const Index index(WriteBytes(bytes));
  EXPECT(index.pir_database() == nullptr);
  EXPECT(index.pir_padding() == nullptr);
  const auto nearest = ReferenceSearch(clusters, table, table.vector(2), 2, 1);
  EXPECT(nearest.size() == 1 && nearest[0].id == 2);
}

void TestBucketsRoundTrip() {
  const Index index(WriteBytes(SmallBytes()));
  EXPECT(index.buckets()->layout().num_lists() == 3);
  EXPECT(index.buckets()->layout().num_buckets() == 2);
  EXPECT(std::ranges::equal(index.buckets()->bucket_of(),
                            SmallBuckets().bucket_of()));
  EXPECT(std::ranges::equal(index.buckets()->lists(0),
                            std::vector<std::uint32_t>{1, 2}));
  EXPECT(std::ranges::equal(index.buckets()->lists(1),
                            std::vector<std::uint32_t>{0}));

  const auto table_values = caracal::testing::UniformTable(8, 600, 3);
  const Corpus table = caracal::server::testing::TempCorpus(8, table_values);
  const auto clusters = KMeans({.num_clusters = 40}).fit(table);
  const ListBuckets assigned = caracal::server::index::AssignBuckets(clusters);
  const Index big(WriteBytes(SerializeBytes(clusters, assigned, table)));
  EXPECT(big.buckets()->layout().num_buckets() == 6);
  EXPECT(std::ranges::equal(big.buckets()->bucket_of(), assigned.bucket_of()));
}

void TestCuckooIndexHasNoBucketMap() {
  const auto path = TempDir() / "index_cuckoo.bin";
  caracal::server::index::WriteIndex(path, SmallClusters(), std::nullopt,
                                     SmallTable(),
                                     *caracal::common::quant::MakeQuantizer());
  const Index index(path);
  EXPECT(!index.buckets().has_value());
  EXPECT(index.num_lists() == 3);
  const Index colored(WriteBytes(SmallBytes()));
  EXPECT((index.pir_database() == nullptr) ==
         (colored.pir_database() == nullptr));
  const auto contents = ReadIndexContents(path);
  EXPECT(!contents.buckets.has_value());
  const auto clusters = SmallClusters();
  for (std::size_t j = 0; j < clusters.size(); ++j) {
    EXPECT(std::ranges::equal(contents.clusters[j].members(),
                              clusters[j].members()));
    EXPECT(std::ranges::equal(index.centroid(j), clusters[j].centroid()));
  }
  const Corpus table = SmallTable();
  for (std::size_t i = 0; i < table.size(); ++i) {
    EXPECT(std::ranges::equal(contents.corpus.vector(i), table.vector(i)));
  }
}

void TestRejectsBucketsForOtherLists() {
  EXPECT(Throws<std::invalid_argument>([] {
    (void)SerializeBytes(SmallClusters(), ListBuckets(2, {0, 1, 0, 1}),
                         SmallTable());
  }));
}

void TestRoundTrip() {
  const auto clusters = SmallClusters();
  const Corpus table = SmallTable();
  const auto path = WriteBytes(SerializeBytes(clusters, table));
  const Index loaded(path);
  const auto contents = ReadIndexContents(path);

  EXPECT(loaded.num_lists() == clusters.size());
  EXPECT(loaded.shape().num_vectors == table.size());
  EXPECT(loaded.dims() == table.dims());
  for (std::size_t j = 0; j < loaded.num_lists(); ++j) {
    EXPECT(std::ranges::equal(contents.clusters[j].members(),
                              clusters[j].members()));
    EXPECT(std::ranges::equal(loaded.centroid(j), clusters[j].centroid()));
  }
  for (std::size_t i = 0; i < table.size(); ++i) {
    EXPECT(std::ranges::equal(contents.corpus.vector(i), table.vector(i)));
  }
}

void TestVectorsViewTheMapping() {
  const auto path = TempDir() / "index_small.bin";
  caracal::server::index::WriteIndex(path, SmallClusters(), SmallBuckets(),
                                     SmallTable(),
                                     *caracal::common::quant::MakeQuantizer());
  const auto contents = ReadIndexContents(path);
  const Corpus& corpus = contents.corpus;

  const std::size_t dims = corpus.dims();
  const std::size_t vector_bytes = dims * sizeof(float);
  const ReadIO file(path);
  const std::uint8_t* block =
      file.bytes().data() + file.size() - corpus.size() * vector_bytes;
  std::size_t position = 0;
  for (const Cluster& cluster : contents.clusters) {
    const auto members = cluster.members();
    for (std::size_t m = 0; m < members.size(); ++m, ++position) {
      EXPECT(corpus.vector(members[m]).data() ==
             corpus.vector(members[0]).data() + m * dims);
      EXPECT(std::memcmp(block + position * vector_bytes,
                         corpus.vector(members[m]).data(), vector_bytes) == 0);
    }
  }

  EXPECT(Throws<std::runtime_error>(
      [&] { Index missing(TempDir() / "index_missing.bin"); }));
  const auto bad = WriteBytes(Bytes{1, 2, 3});
  EXPECT(Throws<std::invalid_argument>([&] { Index broken(bad); }));
}

void TestRejectsMalformedBytes() {
  const Bytes good = SmallBytes();
  const auto rejects = [](Bytes bytes) {
    return Throws<std::invalid_argument>(
        [&] { Index index(WriteBytes(bytes)); });
  };

  EXPECT(rejects(Bytes{}));
  EXPECT(rejects(Bytes(good.begin(), good.end() - 1)));

  Bytes longer = good;
  longer.push_back(0);
  EXPECT(rejects(longer));

  Bytes zero_nc = good;
  SetU32(zero_nc, 0, 0);
  EXPECT(rejects(zero_nc));

  Bytes wrong_n = good;
  SetU32(wrong_n, 1, 6);
  EXPECT(rejects(wrong_n));

  Bytes bad_sizes = good;
  SetU32(bad_sizes, 9, 3);
  EXPECT(rejects(bad_sizes));

  Bytes id_out_of_range = good;
  SetU32(id_out_of_range, 12, 99);
  EXPECT(rejects(id_out_of_range));

  Bytes duplicate_id = good;
  SetU32(duplicate_id, 13, 1);
  EXPECT(rejects(duplicate_id));

  Bytes no_buckets = good;
  SetU32(no_buckets, 17, 0);
  EXPECT(rejects(no_buckets));

  Bytes too_many_buckets = good;
  SetU32(too_many_buckets, 17, 4);
  EXPECT(rejects(too_many_buckets));

  Bytes bucket_out_of_range = good;
  SetU32(bucket_out_of_range, 18, 2);
  EXPECT(rejects(bucket_out_of_range));

  Bytes uneven_buckets = good;
  SetU32(uneven_buckets, 18, 0);
  EXPECT(rejects(uneven_buckets));

  Bytes other_moduli = good;
  other_moduli[96] ^= 1;
  EXPECT(rejects(other_moduli));

  Bytes other_degree = good;
  SetU32(other_degree, 22, 2048);
  EXPECT(rejects(other_degree));

  Bytes two_slices = good;
  SetU32(two_slices, 21, 4097);
  EXPECT(rejects(two_slices));

  Bytes no_pir = good;
  SetU32(no_pir, 21, 0);
  EXPECT(rejects(no_pir));

  Bytes many_moduli = good;
  SetU32(many_moduli, 23, 1000);
  EXPECT(rejects(many_moduli));
}

void TestHundredThousandVectorPipeline() {
  using Clock = std::chrono::steady_clock;
  const auto secs = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  };

  const auto table_values = caracal::testing::UniformTable(128, 100'000);

  const Corpus table = caracal::server::testing::TempCorpus(128, table_values);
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
  const std::size_t head =
      (3 + 316 * 128 + 316 + 100'000 + 1 + 316 + 3) * 4 + 2 * 8;
  const std::size_t words_at = (head + 4095) / 4096 * 4096;
  EXPECT(bytes.size() ==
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
  EXPECT(index.num_lists() == 316);
  EXPECT(index.shape().num_vectors == 100'000);

  const auto queries_values = caracal::testing::UniformTable(128, 20, 7);
  const Corpus queries =
      caracal::server::testing::TempCorpus(128, queries_values);
  const std::size_t k = 10;
  for (const std::size_t nprobe : {1UL, 8UL, 32UL, 316UL}) {
    std::size_t hits = 0;
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto query = queries.vector(q);
      const auto truth = BruteForce(table, query, k);
      const auto got = ReferenceSearch(clusters, table, query, nprobe, k);
      for (const Neighbor& t : truth) {
        hits += std::ranges::any_of(
            got, [&](const Neighbor& g) { return g.id == t.id; });
      }
    }
    std::printf("nprobe=%3zu  recall@10=%.3f\n", nprobe,
                static_cast<double>(hits) / static_cast<double>(20 * k));
    if (nprobe == index.num_lists()) {
      EXPECT(hits == 20 * k);
    }
  }
}

}  // namespace

int main() {
  TestShapeAndLists();
  TestSearchScansOnlyProbedLists();
  TestRejectsBadClusters();
  TestFullProbeMatchesBruteForce();
  TestSerializedLayoutIsExact();
  TestPirDatabaseIsThePackedLists();
  TestWideIndexHasNoPirDatabase();
  TestBucketsRoundTrip();
  TestCuckooIndexHasNoBucketMap();
  TestRejectsBucketsForOtherLists();
  TestRoundTrip();
  TestVectorsViewTheMapping();
  TestRejectsMalformedBytes();
  TestHundredThousandVectorPipeline();
  std::puts("index_test: all checks passed");
  return 0;
}
