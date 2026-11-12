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

#include "seal/seal.h"
#include "src/client/he/he.hpp"
#include "src/client/pir/pir.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/pir/pir.hpp"
#include "src/server/query/service.hpp"
#include "src/server/testing/index_contents.hpp"
#include "src/server/testing/temp_corpus.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"
#include "src/testing/padding.hpp"

namespace {

using caracal::testing::TempDir;
using caracal::testing::Throws;

using caracal::client::he::HeClient;
using caracal::client::pir::PirClient;
using caracal::common::io::WriteIO;
using caracal::common::pir::kPirPlainBits;
using caracal::common::pir::PirHeParams;
using caracal::common::pir::PirParams;
using caracal::server::he::HeServer;
using caracal::server::index::Cluster;
using caracal::server::index::Corpus;
using caracal::server::index::KMeans;
using caracal::server::pir::Answer;
using caracal::server::pir::PirServer;
using caracal::server::query::QueryService;
using caracal::server::testing::ReadIndexContents;

std::filesystem::path WriteIndex(const std::filesystem::path& path) {
  const auto table_values = caracal::testing::UniformTable(16, 2000);
  const Corpus table = caracal::server::testing::TempCorpus(16, table_values);
  caracal::server::index::WriteIndex(
      path, KMeans({.num_clusters = 20}).fit(table), table,
      *caracal::common::quant::MakeQuantizer());
  return path;
}

std::size_t ListWithMembers(std::span<const Cluster> clusters,
                            std::span<const std::uint32_t> values) {
  const std::size_t width = caracal::common::pir::PackedPointValues(16);
  std::vector<std::uint32_t> ids;
  for (std::size_t p = 0; p + width <= values.size(); p += width) {
    std::uint32_t id = 0;
    for (std::size_t b = 0; b < caracal::common::pir::kIdBytes; ++b) {
      id = (id << 8) | ((values[p + 16 + b] / 4) & 0xFF);
    }
    if (id != caracal::common::pir::kPaddingId) {
      ids.push_back(id);
    }
  }
  std::ranges::sort(ids);
  for (std::size_t l = 0; l < clusters.size(); ++l) {
    const auto members = clusters[l].members();
    std::vector<std::uint32_t> sorted(members.begin(), members.end());
    std::ranges::sort(sorted);
    if (sorted == ids) {
      return l;
    }
  }
  return clusters.size();
}

void TestOpen() {
  const auto path = TempDir() / "service.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 4});
  EXPECT(service.dims() == 16);
  EXPECT(service.num_vectors() == 2000);
  EXPECT(service.num_lists() == 20);
  EXPECT(service.nprobe() == 4);
}

void TestDefaultNprobe() {
  const auto path = TempDir() / "service_default.bin";
  (void)WriteIndex(path);
  EXPECT(QueryService::Open(path).nprobe() == 6);  // round(1.23 * sqrt(20))
}

void TestNprobeClampedToListCount() {
  const auto path = TempDir() / "service_clamp.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 1000});
  EXPECT(service.nprobe() == 20);
}

void TestFetchListsAnswersEveryBucket() {
  const auto path = TempDir() / "service_batch.bin";
  const auto reference = ReadIndexContents(WriteIndex(path));
  const QueryService service = QueryService::Open(path, {.nprobe = 12});
  const caracal::common::pir::BucketLayout& layout = service.buckets();
  EXPECT(layout.num_labels() == 20);
  EXPECT(layout.batch_size() == 12);
  EXPECT(layout.num_buckets() == 12);
  const PirParams params = service.bucket_pir_params();
  EXPECT(params.num_elements == layout.capacity());
  EXPECT(params.element_coeffs == service.pir_params().element_coeffs);

  const auto he_params = PirHeParams();
  HeClient pir_he0(he_params[0]);
  HeClient pir_he1(he_params[1]);
  const HeServer pir_server_he0(he_params[0], pir_he0.public_key_bytes());
  const HeServer pir_server_he1(he_params[1], pir_he1.public_key_bytes());
  PirClient client(params, pir_he0, pir_he1);
  const auto galois = client.GaloisKeysBytes();
  const PirServer server(params, pir_server_he0, pir_server_he1, galois[0],
                         galois[1]);

  const caracal::server::snapshot::Snapshot snapshot = service.NewSnapshot();
  std::vector<caracal::common::pir::EncodedSelector> selectors;
  std::vector<bool> padded;
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    const auto labels = layout.bucket(b);
    padded.push_back(b % 2 == 1 || labels.empty());
    selectors.push_back(client.EncodeSelector(
        padded.back() ? layout.padding_cell(b) : labels.size() - 1));
  }
  const std::vector<Answer> answers =
      service.FetchLists(server, snapshot, selectors);
  EXPECT(answers.size() == layout.num_buckets());

  const std::size_t len = params.element_coeffs;
  std::size_t shuffled = 0;
  constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    const auto share = client.DecodeReply(answers[b].for_client);
    std::vector<std::uint32_t> values(len);
    for (std::size_t i = 0; i < len; ++i) {
      values[i] = static_cast<std::uint32_t>(
          (share[i] + answers[b].server_shares[i]) % kT);
    }
    std::vector<std::uint32_t> want(len);
    if (padded[b]) {
      for (std::size_t i = 0; i < len; ++i) {
        want[i] = caracal::testing::PaddingValue(i % (16 + 6), 16);
      }
    } else {
      const std::size_t real = ListWithMembers(reference.clusters, values);
      EXPECT(real < reference.clusters.size());
      shuffled += real != layout.bucket(b).back();
      caracal::server::index::PackList(
          reference.clusters[real], reference.corpus,
          *caracal::common::quant::MakeQuantizer(),
          caracal::server::index::PaddedListSize(reference.clusters), want);
    }
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t diff = (values[i] + kT - want[i]) % kT;
      EXPECT(std::min(diff, kT - diff) <= 1);
    }
  }
  EXPECT(shuffled > 0);

  EXPECT(Throws<std::invalid_argument>([&] {
    (void)service.FetchLists(server, snapshot, std::span(selectors).first(11));
  }));
  PirClient whole_client(service.pir_params(), pir_he0, pir_he1);
  const auto whole_keys = whole_client.GaloisKeysBytes();
  const PirServer whole(service.pir_params(), pir_server_he0, pir_server_he1,
                        whole_keys[0], whole_keys[1]);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)service.FetchLists(whole, snapshot, selectors); }));
}

void TestErrors() {
  const auto path = TempDir() / "service_errors.bin";
  (void)WriteIndex(path);

  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)QueryService::Open(path, {.nprobe = 0}); }));
  EXPECT(Throws<std::runtime_error>(
      [] { (void)QueryService::Open(TempDir() / "missing.bin"); }));

  const auto junk = TempDir() / "junk.bin";
  {
    WriteIO out(junk);
    out.Write(std::vector<std::uint8_t>(64, 0xAB));
    out.Close();
  }
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)QueryService::Open(junk); }));
}

}  // namespace

int main() {
  TestOpen();
  TestDefaultNprobe();
  TestNprobeClampedToListCount();
  TestFetchListsAnswersEveryBucket();
  TestErrors();
  std::puts("query_service_test: all checks passed");
  return 0;
}
