#include "src/server/snapshot/snapshot.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/client/he/he.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/common/util/random.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/index.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/reference_search.hpp"
#include "src/server/query/query.hpp"
#include "src/server/snapshot/index_handle.hpp"
#include "src/testing/check.hpp"

namespace {

std::vector<std::uint32_t> Quantize(std::span<const std::float32_t> values) {
  return caracal::common::quant::MakeQuantizer()->Quantize(values);
}

using caracal::server::index::ReferenceSearch;

using caracal::testing::Throws;

using namespace caracal;
using server::snapshot::IndexHandle;
using server::snapshot::Snapshot;

template <typename Shaped>
server::query::Query Valid(const Shaped& x,
                           std::span<const std::float32_t> query,
                           std::size_t nprobe, std::size_t k = 1) {
  return server::query::ValidateQuery(x.shape(), query, nprobe, k);
}

std::vector<server::index::Neighbor> SearchFresh(
    const IndexHandle& handle, std::span<const std::float32_t> query,
    std::size_t nprobe, std::size_t k) {
  const Snapshot snap = handle.NewSnapshot();
  return snap.search(Valid(snap, query, nprobe, k));
}

std::filesystem::path TempPath(const std::string& name) {
  return caracal::testing::TempDir() / name;
}

std::filesystem::path BuildIndexFile(std::size_t dims = 16,
                                     std::size_t num_vecs = 2000,
                                     std::size_t num_lists = 20) {
  static int next = 0;
  const auto path = TempPath("snapshot_" + std::to_string(next++) + ".bin");
  const auto table_values = common::util::UniformTable(dims, num_vecs);
  const server::index::Corpus table =
      server::index::Corpus::CreateTemp(dims, table_values);
  server::index::WriteIndex(
      path, server::index::KMeans({.num_clusters = num_lists}).fit(table),
      table, *common::quant::MakeQuantizer());
  return path;
}

std::unique_ptr<server::index::Index> BuildIndex() {
  return std::make_unique<server::index::Index>(BuildIndexFile());
}

IndexHandle MakeHandle(server::snapshot::IndexHandleOptions options = {}) {
  return IndexHandle(BuildIndexFile(), options);
}

std::vector<std::size_t> Permutation(const Snapshot& s) {
  std::vector<std::size_t> perm(s.shape().num_lists);
  for (std::size_t i = 0; i < perm.size(); ++i) {
    perm[i] = s.real_list_id(i);
  }
  return perm;
}

struct PackedPoint {
  std::vector<std::uint32_t> coords;
  std::uint32_t id = 0;
  std::uint32_t norm = 0;
};

PackedPoint UnpackPoint(std::span<const std::uint32_t> element,
                        std::size_t dims, std::size_t i) {
  const auto bytes = [](std::span<const std::uint32_t> in) {
    std::uint32_t value = 0;
    for (const std::uint32_t b : in) {
      value = (value << 8) | (b >> 2);
    }
    return value;
  };
  const auto p = element.subspan(i * (dims + 6), dims + 6);
  std::vector<std::uint32_t> coords(p.begin(), p.begin() + dims);
  for (std::uint32_t& c : coords) {
    c >>= 2;
  }
  return {.coords = std::move(coords),
          .id = bytes(p.subspan(dims, 3)),
          .norm = bytes(p.subspan(dims + 3, 3))};
}

bool SameNeighbors(const std::vector<server::index::Neighbor>& a,
                   const std::vector<server::index::Neighbor>& b) {
  return std::ranges::equal(a, b, [](const auto& x, const auto& y) {
    return x.id == y.id && x.distance == y.distance;
  });
}

void TestPermutationIsABijection() {
  const IndexHandle handle = MakeHandle();
  for (int trial = 0; trial < 50; ++trial) {
    auto perm = Permutation(handle.NewSnapshot());
    std::ranges::sort(perm);
    for (std::size_t i = 0; i < perm.size(); ++i) {
      EXPECT(perm[i] == i);
    }
  }
  EXPECT(Throws<std::out_of_range>(
      [&] { (void)handle.NewSnapshot().real_list_id(20); }));
}

void TestSearchMatchesIndexWhateverTheShuffle() {
  const auto reference_ptr = BuildIndex();
  const server::index::Index& reference = *reference_ptr;
  const IndexHandle handle = MakeHandle();
  const auto queries_values = common::util::UniformTable(16, 20, 9);
  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(16, queries_values);
  for (const std::size_t nprobe : {1UL, 4UL, 20UL}) {
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto expected = ReferenceSearch(
          reference, Valid(reference, queries.vector(q), nprobe, 10));
      EXPECT(SameNeighbors(SearchFresh(handle, queries.vector(q), nprobe, 10),
                           expected));
      EXPECT(SameNeighbors(SearchFresh(handle, queries.vector(q), nprobe, 10),
                           expected));
    }
  }
}

void TestEachSnapshotGetsItsOwnPermutation() {
  const IndexHandle handle = MakeHandle();
  const auto a = Permutation(handle.NewSnapshot());
  const auto b = Permutation(handle.NewSnapshot());
  EXPECT(a != b);
}

void TestSeededFactoriesAreReproducible() {
  const IndexHandle f1 = MakeHandle({.seed = 7});
  const IndexHandle f2 = MakeHandle({.seed = 7});
  const IndexHandle f3 = MakeHandle({.seed = 8});
  for (int i = 0; i < 5; ++i) {
    const auto p1 = Permutation(f1.NewSnapshot());
    EXPECT(p1 == Permutation(f2.NewSnapshot()));
    EXPECT(p1 != Permutation(f3.NewSnapshot()));
  }
}

void TestPermutationsLookUniform() {
  const IndexHandle handle = MakeHandle({.seed = 123});
  constexpr int kTrials = 20'000;
  std::vector<int> slot0(20, 0);
  for (int t = 0; t < kTrials; ++t) {
    ++slot0[handle.NewSnapshot().real_list_id(0)];
  }
  for (const int count : slot0) {
    EXPECT(count > 820 && count < 1180);
  }
}

void TestSnapshotOutlivesHandle() {
  std::optional<Snapshot> snap;
  {
    const IndexHandle handle = MakeHandle();
    snap.emplace(handle.NewSnapshot());
  }
  const std::vector<std::float32_t> query(16, 0.5F32);
  EXPECT(snap->search(Valid(*snap, query, 3, 5)).size() == 5);
  EXPECT(snap->vector(1999).size() == 16);
}

void TestOpenFromFile() {
  const auto path = BuildIndexFile();
  const server::index::Index reference(path);

  const IndexHandle handle(path);
  EXPECT(handle.NewSnapshot().shape().num_lists == 20);
  const std::vector<std::float32_t> query(16, 0.25F32);
  EXPECT(SameNeighbors(
      SearchFresh(handle, query, 4, 10),
      ReferenceSearch(reference, Valid(reference, query, 4, 10))));
}

void TestEncryptedCentroidDistancesReconstruct() {
  const IndexHandle handle = MakeHandle();
  const auto reference_ptr = BuildIndex();
  const server::index::Index& reference = *reference_ptr;
  client::he::HeClient client;
  const server::he::HeServer server({}, client.public_key_bytes());
  const std::uint64_t t = client.plain_modulus();

  const auto queries_values = common::util::UniformTable(16, 3, 21);

  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(16, queries_values);
  for (std::size_t qi = 0; qi < queries.size(); ++qi) {
    const auto q8 = Quantize(queries.vector(qi));
    std::vector<seal::Ciphertext> enc_query;
    for (const auto v : q8) {
      enc_query.push_back(client.Encrypt(std::vector<std::uint64_t>{v}));
    }

    const Snapshot snap = handle.NewSnapshot();
    auto result = snap.encrypted_centroid_distances(
        server, server::query::ValidateEncryptedQuery(
                    snap.shape(), enc_query, server.params().plain_bits));
    EXPECT(result.for_client.size() == 1);
    EXPECT(result.labels.size() == 20 && result.server_shares.size() == 20);

    const auto ip_client = client.Decrypt(result.for_client[0]);
    const std::uint64_t q2 = common::quant::SquaredNorm(q8);
    for (std::size_t s = 0; s < 20; ++s) {
      EXPECT(result.labels[s] == s);
      const std::uint64_t d_client = (q2 - 2 * ip_client[s]) & (t - 1);
      const std::uint64_t got = (d_client + result.server_shares[s]) & (t - 1);

      const auto c8 = Quantize(reference.centroid(snap.real_list_id(s)));
      std::uint64_t want = 0;
      for (std::size_t j = 0; j < q8.size(); ++j) {
        const std::int64_t diff = std::int64_t{q8[j]} - std::int64_t{c8[j]};
        want += static_cast<std::uint64_t>(diff * diff);
      }
      const std::uint64_t err = (got + t - want) % t;
      EXPECT(std::min(err, t - err) <= 2);
    }
  }
}

void TestPackListsRoundTrip() {
  const auto path = BuildIndexFile();
  const server::index::Index index(path);
  const IndexHandle handle(path);
  const auto packed = handle.NewSnapshot().pack_lists();
  EXPECT(packed == handle.NewSnapshot().pack_lists());
  EXPECT(std::ranges::all_of(
      packed, [](std::uint32_t v) { return v <= 0x3FD && (v & 3) == 1; }));

  std::size_t longest = 0;
  for (std::size_t l = 0; l < index.num_lists(); ++l) {
    longest = std::max(longest, index.clusters()[l].size());
  }
  const std::size_t ev = longest * (16 + 6);
  EXPECT(packed.size() == index.num_lists() * ev);

  std::size_t padding = 0;
  for (std::size_t l = 0; l < index.num_lists(); ++l) {
    const auto element = std::span(packed).subspan(l * ev, ev);
    const auto members = index.clusters()[l].members();
    for (std::size_t i = 0; i < longest; ++i) {
      const PackedPoint p = UnpackPoint(element, 16, i);
      if (i < members.size()) {
        const auto q = Quantize(index.corpus().vector(members[i]));
        EXPECT(p.id == members[i]);
        EXPECT(p.coords == q);
        EXPECT(p.norm == common::quant::SquaredNorm(q));
      } else {
        ++padding;
        EXPECT(p.id == 0xFFFFFF);
        EXPECT(std::ranges::all_of(p.coords,
                                   [](std::uint32_t c) { return c == 0; }));
        EXPECT(p.norm == common::quant::MaxQuantizedDistance(16));
      }
    }
  }
  EXPECT(padding == index.num_lists() * longest - index.num_vectors());
}

void TestPackListsRejectsWideIndex() {
  const IndexHandle wide(BuildIndexFile(259, 10, 2));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)wide.NewSnapshot().pack_lists(); }));
  EXPECT(!wide.NewSnapshot().pir_params().has_value());
  EXPECT(IndexHandle(BuildIndexFile()).NewSnapshot().pir_params().has_value());
}

void TestConcurrentSnapshots() {
  const IndexHandle handle = MakeHandle();
  const std::vector<std::float32_t> query(16, 0.5F32);
  const auto expected = SearchFresh(handle, query, 4, 10);
  std::vector<std::thread> threads;
  std::vector<bool> ok(8, false);
  for (std::size_t t = 0; t < 8; ++t) {
    threads.emplace_back([&, t] {
      bool all = true;
      for (int i = 0; i < 50; ++i) {
        all = all && SameNeighbors(SearchFresh(handle, query, 4, 10), expected);
      }
      ok[t] = all;
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT(std::ranges::all_of(ok, [](bool b) { return b; }));
}

}  // namespace

int main() {
  TestPermutationIsABijection();
  TestSearchMatchesIndexWhateverTheShuffle();
  TestEachSnapshotGetsItsOwnPermutation();
  TestSeededFactoriesAreReproducible();
  TestPermutationsLookUniform();
  TestSnapshotOutlivesHandle();
  TestOpenFromFile();
  TestEncryptedCentroidDistancesReconstruct();
  TestPackListsRoundTrip();
  TestPackListsRejectsWideIndex();
  TestConcurrentSnapshots();
  std::puts("snapshot_test: all checks passed");
  return 0;
}
