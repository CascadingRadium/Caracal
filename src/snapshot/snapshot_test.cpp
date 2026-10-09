#include "src/snapshot/snapshot.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "src/algo/kmeans.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"
#include "src/io/write_io.hpp"
#include "src/ivf/ivf_index.hpp"
#include "src/snapshot/index_handle.hpp"
#include "src/utils/he_client.hpp"
#include "src/utils/he_server.hpp"
#include "src/utils/quantize.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using namespace caracal;
using snapshot::Snapshot;
using snapshot::IndexHandle;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// 2,000 x 16 random vectors in 20 lists.
index::Index BuildIndex() {
  data::VectorTable table(data::VectorGenerator(16, 2000));
  auto clusters = algo::KMeans({.num_clusters = 20}).fit(table);
  return index::Index(std::move(clusters), std::move(table));
}

// A handle over BuildIndex(), written to a fresh file (a live mapping must
// never see its file rewritten).
IndexHandle MakeHandle(snapshot::IndexHandleOptions options = {}) {
  static int next = 0;
  const char* dir = std::getenv("TEST_TMPDIR");
  const auto path = (dir != nullptr ? std::filesystem::path(dir)
                                    : std::filesystem::temp_directory_path()) /
                    ("handle_" + std::to_string(next++) + ".bin");
  io::WriteIO::Write(path, BuildIndex().serialize());
  return IndexHandle(path, options);
}

std::vector<std::size_t> Permutation(const Snapshot& s) {
  std::vector<std::size_t> perm(s.num_lists());
  for (std::size_t i = 0; i < perm.size(); ++i) {
    perm[i] = s.real_list_id(i);
  }
  return perm;
}

bool SameNeighbors(const std::vector<index::Neighbor>& a,
                   const std::vector<index::Neighbor>& b) {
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
      CHECK(perm[i] == i);
    }
  }
}

void TestShuffledIdsTranslateToRealLists() {
  const index::Index reference = BuildIndex();
  const IndexHandle handle = MakeHandle();  // same seed, same index
  const Snapshot snap = handle.NewSnapshot();
  for (std::size_t s = 0; s < snap.num_lists(); ++s) {
    const std::size_t real = snap.real_list_id(s);
    CHECK(std::ranges::equal(snap.centroid(s), reference.centroid(real)));
    CHECK(std::ranges::equal(snap.list(s), reference.list(real)));
    CHECK(snap.list_size(s) == reference.list_size(real));
  }
  CHECK(Throws<std::out_of_range>([&] { (void)snap.list(snap.num_lists()); }));
}

void TestProbeReturnsShuffledIdsOfNearestLists() {
  const index::Index reference = BuildIndex();
  const IndexHandle handle = MakeHandle();
  const data::VectorTable queries(data::VectorGenerator(16, 10, 5));
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const Snapshot snap = handle.NewSnapshot();
    const auto shuffled = snap.probe(queries.row(q), 5);
    const auto real = reference.probe(queries.row(q), 5);
    CHECK(shuffled.size() == 5);
    for (std::size_t i = 0; i < 5; ++i) {
      CHECK(snap.real_list_id(shuffled[i]) == real[i]);
    }
  }
}

void TestSearchMatchesIndexWhateverTheShuffle() {
  const index::Index reference = BuildIndex();
  const IndexHandle handle = MakeHandle();
  const data::VectorTable queries(data::VectorGenerator(16, 20, 9));
  for (const std::size_t nprobe : {1UL, 4UL, 20UL}) {
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto expected = reference.search(queries.row(q), nprobe, 10);
      // Two snapshots, two permutations, the same answer.
      CHECK(SameNeighbors(
          handle.NewSnapshot().search(queries.row(q), nprobe, 10), expected));
      CHECK(SameNeighbors(
          handle.NewSnapshot().search(queries.row(q), nprobe, 10), expected));
    }
  }
}

void TestEachSnapshotGetsItsOwnPermutation() {
  const IndexHandle handle = MakeHandle();
  const auto a = Permutation(handle.NewSnapshot());
  const auto b = Permutation(handle.NewSnapshot());
  // 20! permutations: two random ones coincide with probability ~4e-19.
  CHECK(a != b);
}

void TestSeededFactoriesAreReproducible() {
  const IndexHandle f1 = MakeHandle({.seed = 7});
  const IndexHandle f2 = MakeHandle({.seed = 7});
  const IndexHandle f3 = MakeHandle({.seed = 8});
  for (int i = 0; i < 5; ++i) {
    const auto p1 = Permutation(f1.NewSnapshot());
    CHECK(p1 == Permutation(f2.NewSnapshot()));
    CHECK(p1 != Permutation(f3.NewSnapshot()));
  }
}

// Each real list should land in each shuffled slot about equally often.
void TestPermutationsLookUniform() {
  const IndexHandle handle = MakeHandle({.seed = 123});
  constexpr int kTrials = 20'000;
  std::vector<int> slot0(20, 0);
  for (int t = 0; t < kTrials; ++t) {
    ++slot0[handle.NewSnapshot().real_list_id(0)];
  }
  // Expected 1,000 each; the bound is about 6 standard deviations.
  for (const int count : slot0) {
    CHECK(count > 820 && count < 1180);
  }
}

void TestSnapshotOutlivesHandle() {
  std::optional<Snapshot> snap;
  {
    const IndexHandle handle = MakeHandle();
    snap.emplace(handle.NewSnapshot());
  }
  const std::vector<std::float32_t> query(16, 0.5F32);
  CHECK(snap->search(query, 3, 5).size() == 5);
  CHECK(snap->vector(1999).size() == 16);
}

void TestOpenFromFileMapsVectors() {
  const char* dir = std::getenv("TEST_TMPDIR");
  const auto path = (dir != nullptr ? std::filesystem::path(dir)
                                    : std::filesystem::temp_directory_path()) /
                    "snapshot.bin";
  const index::Index reference = BuildIndex();
  io::WriteIO::Write(path, reference.serialize());

  const IndexHandle handle(path);
  const Snapshot shape = handle.NewSnapshot();
  CHECK(shape.vectors_mapped());
  CHECK(shape.num_lists() == 20);
  const std::vector<std::float32_t> query(16, 0.25F32);
  CHECK(SameNeighbors(handle.NewSnapshot().search(query, 4, 10),
                      reference.search(query, 4, 10)));
}

void TestReverseMappingInvertsShuffle() {
  const IndexHandle handle = MakeHandle();
  const Snapshot snap = handle.NewSnapshot();
  for (std::size_t s = 0; s < snap.num_lists(); ++s) {
    CHECK(snap.shuffled_list_id(snap.real_list_id(s)) == s);
    CHECK(snap.real_list_id(snap.shuffled_list_id(s)) == s);
  }
  CHECK(Throws<std::out_of_range>([&] { (void)snap.shuffled_list_id(20); }));
}

// Plaintext step 2: the index's (real ID, dist) payload relabeled through the
// reverse map, rows in shuffled-ID order.
void TestPlaintextCentroidDistancesAreRelabeled() {
  const index::Index reference = BuildIndex();
  const IndexHandle handle = MakeHandle();
  const Snapshot snap = handle.NewSnapshot();
  const std::vector<std::float32_t> query(16, 0.4F32);

  const auto real = reference.centroid_distances(query);
  const auto rows = snap.centroid_distances(query);
  CHECK(rows.size() == 20);
  for (std::size_t s = 0; s < rows.size(); ++s) {
    CHECK(rows[s].list_id == s);
    CHECK(rows[s].distance == real[snap.real_list_id(s)].distance);
  }
}

// Step 2 under HE: shares from the client (decrypt) and the server
// (server_shares) reconstruct each row's quantized squared distance, +-2.
void TestEncryptedCentroidDistancesReconstruct() {
  const IndexHandle handle = MakeHandle();
  const index::Index reference = BuildIndex();
  utils::HeClient client;
  const utils::HeServer server({}, client.public_key_bytes());
  const std::uint64_t t = client.plain_modulus();

  const data::VectorTable queries(data::VectorGenerator(16, 3, 21));
  for (std::size_t qi = 0; qi < queries.size(); ++qi) {
    const auto q8 = utils::Quantize8(queries.row(qi));
    std::vector<seal::Ciphertext> enc_query;
    for (const auto v : q8) {
      enc_query.push_back(client.Encrypt(std::vector<std::uint64_t>{v}));
    }

    const Snapshot snap = handle.NewSnapshot();
    auto result = snap.encrypted_centroid_distances(server, enc_query);
    CHECK(result.for_client.size() == 1);
    CHECK(result.labels.size() == 20 && result.server_shares.size() == 20);

    const auto ip_client = client.Decrypt(result.for_client[0]);
    const std::uint64_t q2 = utils::SquaredNorm(q8);
    for (std::size_t s = 0; s < 20; ++s) {
      CHECK(result.labels[s] == s);
      const std::uint64_t d_client = (q2 - 2 * ip_client[s]) & (t - 1);
      const std::uint64_t got = (d_client + result.server_shares[s]) & (t - 1);

      // Plaintext reference on the same quantized values, real list behind s.
      const auto c8 =
          utils::Quantize8(reference.centroid(snap.real_list_id(s)));
      std::uint64_t want = 0;
      for (std::size_t j = 0; j < q8.size(); ++j) {
        const std::int64_t diff = std::int64_t{q8[j]} - std::int64_t{c8[j]};
        want += static_cast<std::uint64_t>(diff * diff);
      }
      const std::uint64_t err = (got + t - want) % t;
      CHECK(std::min(err, t - err) <= 2);
    }
  }

  const Snapshot snap = handle.NewSnapshot();
  CHECK(Throws<std::invalid_argument>([&] {
    (void)snap.encrypted_centroid_distances(server,
                                            std::vector<seal::Ciphertext>(3));
  }));
}

void TestConcurrentSnapshots() {
  const IndexHandle handle = MakeHandle();
  const std::vector<std::float32_t> query(16, 0.5F32);
  const auto expected = handle.NewSnapshot().search(query, 4, 10);
  std::vector<std::thread> threads;
  std::vector<bool> ok(8, false);
  for (std::size_t t = 0; t < 8; ++t) {
    threads.emplace_back([&, t] {
      bool all = true;
      for (int i = 0; i < 50; ++i) {
        all = all && SameNeighbors(handle.NewSnapshot().search(query, 4, 10),
                                   expected);
      }
      ok[t] = all;
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  CHECK(std::ranges::all_of(ok, [](bool b) { return b; }));
}

}  // namespace

int main() {
  TestPermutationIsABijection();
  TestShuffledIdsTranslateToRealLists();
  TestProbeReturnsShuffledIdsOfNearestLists();
  TestSearchMatchesIndexWhateverTheShuffle();
  TestEachSnapshotGetsItsOwnPermutation();
  TestSeededFactoriesAreReproducible();
  TestPermutationsLookUniform();
  TestSnapshotOutlivesHandle();
  TestOpenFromFileMapsVectors();
  TestReverseMappingInvertsShuffle();
  TestPlaintextCentroidDistancesAreRelabeled();
  TestEncryptedCentroidDistancesReconstruct();
  TestConcurrentSnapshots();
  std::puts("snapshot_test: all checks passed");
  return 0;
}
