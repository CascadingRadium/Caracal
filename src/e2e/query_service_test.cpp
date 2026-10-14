#include "src/server/query_service.hpp"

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
#include "src/client/he_client.hpp"
#include "src/client/pir_client.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/util/quantize.hpp"
#include "src/common/util/random.hpp"
#include "src/server/he_server.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/index.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/reference_search.hpp"
#include "src/server/pir_server.hpp"
#include "src/testing/check.hpp"
#include "src/testing/padding.hpp"

namespace {

using caracal::testing::TempDir;
using caracal::testing::Throws;

using caracal::client::HeClient;
using caracal::client::PirClient;
using caracal::common::io::WriteIO;
using caracal::common::pir::kPirPlainBits;
using caracal::common::pir::PirHeParams;
using caracal::common::pir::PirParams;
using caracal::common::util::Quantize8;
using caracal::common::util::UniformTable;
using caracal::server::Answer;
using caracal::server::HeServer;
using caracal::server::PirServer;
using caracal::server::QueryService;
using caracal::server::index::Corpus;
using caracal::server::index::Index;
using caracal::server::index::KMeans;
using caracal::server::index::ReferenceSearch;

std::filesystem::path WriteIndex(const std::filesystem::path& path) {
  const auto table_values = UniformTable(16, 2000);
  const Corpus table = Corpus::CreateTemp(16, table_values);
  caracal::server::index::WriteIndex(
      path, KMeans({.num_clusters = 20}).fit(table), table);
  return path;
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

void TestSearchReturnsIdsMatchingTheIndex() {
  const auto path = TempDir() / "service_search.bin";
  const Index reference(WriteIndex(path));
  const QueryService service = QueryService::Open(path, {.nprobe = 4});

  const auto queries_values = UniformTable(16, 10, 5);

  const Corpus queries = Corpus::CreateTemp(16, queries_values);
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const auto ids = service.Search(queries.vector(q), 10);
    const auto expected = ReferenceSearch(
        reference, caracal::server::query::ValidateQuery(
                       reference.shape(), queries.vector(q), 4, 10));
    EXPECT(ids.size() == expected.size());
    for (std::size_t r = 0; r < ids.size(); ++r) {
      EXPECT(ids[r] == expected[r].id);
    }
  }
}

void TestGetVectorsReturnsRowsInOrder() {
  const auto path = TempDir() / "service_vectors.bin";
  const Index reference(WriteIndex(path));
  const QueryService service = QueryService::Open(path);

  const std::vector<std::uint32_t> ids = {1999, 0, 7, 7};
  const auto vectors = service.GetVectors(ids);
  EXPECT(vectors.size() == ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto row = reference.corpus().vector(ids[i]);
    EXPECT(vectors[i] == std::vector<std::float32_t>(row.begin(), row.end()));
  }
  EXPECT(service.GetVectors(std::vector<std::uint32_t>{}).empty());
}

void TestSearchIsStableAcrossShuffles() {
  const auto path = TempDir() / "service_stable.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 4});
  const std::vector<std::float32_t> query(16, 0.3F32);
  const auto first = service.Search(query, 10);
  for (int i = 0; i < 20; ++i) {
    EXPECT(service.Search(query, 10) == first);
  }
}

void TestDefaultNprobe() {
  const auto path = TempDir() / "service_default.bin";
  (void)WriteIndex(path);
  EXPECT(QueryService::Open(path).nprobe() == 7);
}

void TestNprobeClampedToListCount() {
  const auto path = TempDir() / "service_clamp.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 1000});
  EXPECT(service.nprobe() == 20);
}

void TestFetchListsAnswersEveryBucket() {
  const auto path = TempDir() / "service_batch.bin";
  (void)WriteIndex(path);
  const QueryService service =
      QueryService::Open(path, {.nprobe = 4, .shuffle_seed = 11});
  const caracal::common::pir::BucketLayout& layout = service.buckets();
  EXPECT(layout.num_labels() == 20);
  EXPECT(layout.batch_size() == 4);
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
      service.FetchLists(server, snapshot, selectors, 2);
  EXPECT(answers.size() == layout.num_buckets());

  const auto lists = snapshot.pack_lists();
  const std::size_t len = params.element_coeffs;
  std::size_t shuffled = 0;
  constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    const auto share = client.DecodeReply(answers[b].for_client);
    const std::size_t real =
        padded[b] ? 0 : snapshot.real_list_id(layout.bucket(b).back());
    shuffled += !padded[b] && real != layout.bucket(b).back();
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t sum = (share[i] + answers[b].server_shares[i]) % kT;
      const std::uint64_t want =
          padded[b] ? caracal::testing::PaddingValue(i % (16 + 6), 16)
                    : lists[real * len + i];
      const std::uint64_t diff = (sum + kT - want) % kT;
      EXPECT(std::min(diff, kT - diff) <= 1);
    }
  }
  EXPECT(shuffled > 0);

  EXPECT(Throws<std::invalid_argument>([&] {
    (void)service.FetchLists(server, snapshot, std::span(selectors).first(11),
                             2);
  }));
  PirClient whole_client(service.pir_params(), pir_he0, pir_he1);
  const auto whole_keys = whole_client.GaloisKeysBytes();
  const PirServer whole(service.pir_params(), pir_server_he0, pir_server_he1,
                        whole_keys[0], whole_keys[1]);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)service.FetchLists(whole, snapshot, selectors, 2); }));
}

void TestErrors() {
  const auto path = TempDir() / "service_errors.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path);

  const std::vector<std::float32_t> wrong_dims(3, 0.0F32);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)service.Search(wrong_dims, 5); }));
  const std::vector<std::float32_t> query(16, 0.5F32);
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)service.Search(query, 0); }));
  EXPECT(Throws<std::out_of_range>(
      [&] { (void)service.GetVectors(std::vector<std::uint32_t>{2000}); }));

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
  TestSearchReturnsIdsMatchingTheIndex();
  TestGetVectorsReturnsRowsInOrder();
  TestSearchIsStableAcrossShuffles();
  TestDefaultNprobe();
  TestNprobeClampedToListCount();
  TestFetchListsAnswersEveryBucket();
  TestErrors();
  std::puts("query_service_test: all checks passed");
  return 0;
}
