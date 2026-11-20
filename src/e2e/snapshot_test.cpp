#include "src/server/snapshot/snapshot.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "src/client/he/he.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/list_buckets.hpp"
#include "src/server/query/query.hpp"
#include "src/server/snapshot/index_handle.hpp"
#include "src/server/testing/index_contents.hpp"
#include "src/server/testing/temp_corpus.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using namespace caracal;
using server::snapshot::IndexHandle;
using server::snapshot::Snapshot;

constexpr std::size_t kDims = 16;
constexpr std::size_t kLists = 20;

std::filesystem::path BuildIndexFile(std::size_t dims = kDims,
                                     std::size_t num_vecs = 2000,
                                     std::size_t num_lists = kLists,
                                     bool colored = true) {
  static int next = 0;
  const auto path =
      testing::TempDir() / ("snapshot_" + std::to_string(next++) + ".bin");
  const auto table_values = testing::UniformTable(dims, num_vecs);
  const server::index::Corpus table =
      server::testing::TempCorpus(dims, table_values);
  const auto clusters =
      server::index::KMeans({.num_clusters = num_lists}).fit(table);
  std::optional<server::index::ListBuckets> buckets;
  if (colored) {
    buckets.emplace(server::index::AssignBuckets(clusters));
  }
  server::index::WriteIndex(path, clusters, buckets, table,
                            *common::quant::MakeQuantizer());
  return path;
}

std::vector<std::uint32_t> Quantize(std::span<const std::float32_t> values) {
  return common::quant::MakeQuantizer()->Quantize(values);
}

std::uint64_t SquaredDistance(std::span<const std::uint32_t> a,
                              std::span<const std::uint32_t> b) {
  std::uint64_t sum = 0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    const std::int64_t diff = std::int64_t{a[j]} - std::int64_t{b[j]};
    sum += static_cast<std::uint64_t>(diff * diff);
  }
  return sum;
}

class Prober {
 public:
  Prober() : server_({}, client_.public_key_bytes()) {}

  [[nodiscard]] std::vector<seal::Ciphertext> Encrypt(
      std::span<const std::uint32_t> q8) {
    std::vector<seal::Ciphertext> enc;
    for (const std::uint32_t v : q8) {
      enc.push_back(client_.Encrypt(std::vector<std::uint64_t>{v}));
    }
    return enc;
  }
  [[nodiscard]] server::snapshot::EncryptedCentroidDistances Evaluate(
      const Snapshot& snap, std::span<const seal::Ciphertext> enc) const {
    return snap.encrypted_centroid_distances(
        server_, server::query::ValidateEncryptedQuery(
                     snap.shape(), enc, server_.params().plain_bits));
  }
  [[nodiscard]] std::vector<std::uint64_t> Distances(
      const server::snapshot::EncryptedCentroidDistances& result,
      std::span<const std::uint32_t> q8) {
    const std::uint64_t t = client_.plain_modulus();
    const std::uint64_t q2 = common::quant::SquaredNorm(q8);
    const auto ip_client = client_.Decrypt(result.for_client[0]);
    std::vector<std::uint64_t> out(result.server_shares.size());
    for (std::size_t s = 0; s < out.size(); ++s) {
      const std::uint64_t d_client = (q2 - 2 * ip_client[s]) & (t - 1);
      out[s] = (d_client + result.server_shares[s]) & (t - 1);
    }
    return out;
  }
  [[nodiscard]] std::vector<std::uint64_t> Distances(
      const Snapshot& snap, std::span<const std::uint32_t> q8) {
    return Distances(Evaluate(snap, Encrypt(q8)), q8);
  }
  [[nodiscard]] std::uint64_t plain_modulus() const noexcept {
    return client_.plain_modulus();
  }

 private:
  client::he::HeClient client_;
  server::he::HeServer server_;
};

std::vector<std::vector<std::uint32_t>> QuantizedCentroids(
    const std::filesystem::path& path) {
  const auto contents = server::testing::ReadIndexContents(path);
  std::vector<std::vector<std::uint32_t>> out;
  for (const auto& cluster : contents.clusters) {
    out.push_back(Quantize(cluster.centroid()));
  }
  return out;
}

std::vector<std::size_t> ObservedPermutation(
    Prober& prober, const Snapshot& snap,
    const std::vector<std::vector<std::uint32_t>>& centroids) {
  std::vector<std::size_t> perm(centroids.size(), centroids.size());
  for (std::size_t real = 0; real < centroids.size(); ++real) {
    const auto dist = prober.Distances(snap, centroids[real]);
    const auto row =
        static_cast<std::size_t>(std::ranges::min_element(dist) - dist.begin());
    EXPECT(dist[row] <= 2);
    perm[row] = real;
  }
  return perm;
}

void TestEachSnapshotShufflesTheLists() {
  const auto path = BuildIndexFile();
  const IndexHandle handle(path);
  const auto centroids = QuantizedCentroids(path);
  Prober prober;
  std::vector<std::vector<std::size_t>> perms;
  for (int trial = 0; trial < 4; ++trial) {
    auto perm = ObservedPermutation(prober, handle.NewSnapshot(), centroids);
    perms.push_back(perm);
    std::ranges::sort(perm);
    for (std::size_t i = 0; i < perm.size(); ++i) {
      EXPECT(perm[i] == i);
    }
  }
  EXPECT(perms[0] != perms[1] || perms[1] != perms[2]);
  std::vector<std::size_t> identity(kLists);
  for (std::size_t i = 0; i < kLists; ++i) {
    identity[i] = i;
  }
  EXPECT(
      std::ranges::any_of(perms, [&](const auto& p) { return p != identity; }));
}

void TestLabelsKeepBucketsTogether() {
  const auto path = BuildIndexFile();
  const IndexHandle handle(path);
  const auto contents = server::testing::ReadIndexContents(path);
  const auto centroids = QuantizedCentroids(path);
  const common::pir::BucketLayout& layout = handle.buckets()->layout();
  EXPECT(layout.num_lists() == kLists);
  EXPECT(layout.num_buckets() == 4);
  Prober prober;
  std::set<std::vector<std::uint32_t>> label_orders;
  std::set<std::vector<std::size_t>> list_of_labels;
  for (int trial = 0; trial < 6; ++trial) {
    const Snapshot snap = handle.NewSnapshot();
    std::vector<std::uint32_t> label_of(kLists);
    std::vector<std::uint32_t> labels;
    for (std::size_t real = 0; real < kLists; ++real) {
      const auto result =
          prober.Evaluate(snap, prober.Encrypt(centroids[real]));
      const auto dist = prober.Distances(result, centroids[real]);
      const auto row = static_cast<std::size_t>(std::ranges::min_element(dist) -
                                                dist.begin());
      EXPECT(dist[row] <= 2);
      label_of[real] = result.labels[row];
      if (real == 0) {
        labels = result.labels;
      }
    }
    label_orders.insert(labels);
    std::vector<std::size_t> real_bucket_of_fake(layout.num_buckets(), kLists);
    std::vector<std::size_t> list_of_label(kLists);
    for (std::size_t real = 0; real < kLists; ++real) {
      const std::size_t fake = layout.bucket_of(label_of[real]);
      const std::size_t bucket = contents.buckets->bucket_of()[real];
      EXPECT(real_bucket_of_fake[fake] == kLists ||
             real_bucket_of_fake[fake] == bucket);
      real_bucket_of_fake[fake] = bucket;
      list_of_label[label_of[real]] = real;
    }
    list_of_labels.insert(list_of_label);
  }
  EXPECT(label_orders.size() > 1);
  EXPECT(list_of_labels.size() > 1);
}

void TestCuckooLabelsAreAFreshPermutation() {
  const auto path = BuildIndexFile(kDims, 2000, kLists, false);
  const IndexHandle handle(path);
  EXPECT(!handle.buckets().has_value());
  const auto centroids = QuantizedCentroids(path);
  Prober prober;
  std::set<std::vector<std::uint32_t>> label_of_lists;
  for (int trial = 0; trial < 4; ++trial) {
    const Snapshot snap = handle.NewSnapshot();
    std::vector<std::uint32_t> label_of(kLists);
    for (std::size_t real = 0; real < kLists; ++real) {
      const auto result =
          prober.Evaluate(snap, prober.Encrypt(centroids[real]));
      const auto dist = prober.Distances(result, centroids[real]);
      const auto row = static_cast<std::size_t>(std::ranges::min_element(dist) -
                                                dist.begin());
      EXPECT(dist[row] <= 2);
      label_of[real] = result.labels[row];
    }
    std::vector<std::uint32_t> sorted = label_of;
    std::ranges::sort(sorted);
    for (std::size_t i = 0; i < kLists; ++i) {
      EXPECT(sorted[i] == i);
    }
    label_of_lists.insert(label_of);
  }
  EXPECT(label_of_lists.size() > 1);
}

void TestEncryptedCentroidDistancesReconstruct() {
  const auto path = BuildIndexFile();
  const IndexHandle handle(path);
  const auto centroids = QuantizedCentroids(path);
  Prober prober;
  const std::uint64_t t = prober.plain_modulus();

  const auto queries = testing::UniformTable(kDims, 3, 21);
  for (std::size_t qi = 0; qi < 3; ++qi) {
    const auto q8 = Quantize(std::span(queries).subspan(qi * kDims, kDims));
    const Snapshot snap = handle.NewSnapshot();
    const auto result = prober.Evaluate(snap, prober.Encrypt(q8));
    EXPECT(result.for_client.size() == 1);
    EXPECT(result.labels.size() == kLists &&
           result.server_shares.size() == kLists);
    auto labels = result.labels;
    std::ranges::sort(labels);
    for (std::size_t s = 0; s < kLists; ++s) {
      EXPECT(labels[s] == s);
    }

    auto got = prober.Distances(result, q8);
    std::vector<std::uint64_t> want;
    for (const auto& c8 : centroids) {
      want.push_back(SquaredDistance(q8, c8));
    }
    std::ranges::sort(got);
    std::ranges::sort(want);
    for (std::size_t s = 0; s < kLists; ++s) {
      const std::uint64_t err = (got[s] + t - want[s]) % t;
      EXPECT(std::min(err, t - err) <= 2);
    }
  }
}

void TestSnapshotOutlivesHandle() {
  const auto path = BuildIndexFile();
  const auto centroids = QuantizedCentroids(path);
  std::optional<Snapshot> snap;
  {
    const IndexHandle handle(path);
    snap.emplace(handle.NewSnapshot());
  }
  EXPECT(snap->shape().num_lists == kLists);
  EXPECT(snap->shape().num_vectors == 2000);
  Prober prober;
  const auto dist = prober.Distances(*snap, centroids[0]);
  EXPECT(*std::ranges::min_element(dist) <= 2);
}

void TestPirOnlyForIndexesThatFitTheLayout() {
  const IndexHandle wide(BuildIndexFile(259, 10, 2));
  EXPECT(!wide.NewSnapshot().pir_params().has_value());
  EXPECT(IndexHandle(BuildIndexFile()).NewSnapshot().pir_params().has_value());
}

void TestConcurrentSnapshots() {
  const auto path = BuildIndexFile();
  const IndexHandle handle(path);
  const auto centroids = QuantizedCentroids(path);
  Prober prober;
  const auto enc = prober.Encrypt(centroids[3]);
  std::vector<std::optional<server::snapshot::EncryptedCentroidDistances>>
      results(8);
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < results.size(); ++t) {
    threads.emplace_back([&, t] {
      const Snapshot snap = handle.NewSnapshot();
      results[t] = prober.Evaluate(snap, enc);
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  for (const auto& result : results) {
    const auto dist = prober.Distances(*result, centroids[3]);
    EXPECT(*std::ranges::min_element(dist) <= 2);
  }
}

}  // namespace

int main() {
  TestEachSnapshotShufflesTheLists();
  TestLabelsKeepBucketsTogether();
  TestCuckooLabelsAreAFreshPermutation();
  TestEncryptedCentroidDistancesReconstruct();
  TestSnapshotOutlivesHandle();
  TestPirOnlyForIndexesThatFitTheLayout();
  TestConcurrentSnapshots();
  std::puts("snapshot_test: all checks passed");
  return 0;
}
