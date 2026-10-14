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
#include "src/server/pir_server.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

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

// Builds a 2,000 x 16 index, writes it to disk, and returns the path.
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
  CHECK(service.dims() == 16);
  CHECK(service.num_vectors() == 2000);
  CHECK(service.num_lists() == 20);
  CHECK(service.nprobe() == 4);
}

void TestSearchReturnsIdsMatchingTheIndex() {
  const auto path = TempDir() / "service_search.bin";
  const Index reference(WriteIndex(path));
  const QueryService service = QueryService::Open(path, {.nprobe = 4});

  const auto queries_values = UniformTable(16, 10, 5);

  const Corpus queries = Corpus::CreateTemp(16, queries_values);
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const auto ids = service.Search(queries.vector(q), 10);
    const auto expected =
        reference.search(caracal::server::query::ValidateQuery(
            reference.shape(), queries.vector(q), 4, 10));
    CHECK(ids.size() == expected.size());
    for (std::size_t r = 0; r < ids.size(); ++r) {
      CHECK(ids[r] == expected[r].id);
    }
  }
}

void TestGetVectorsReturnsRowsInOrder() {
  const auto path = TempDir() / "service_vectors.bin";
  const Index reference(WriteIndex(path));
  const QueryService service = QueryService::Open(path);

  const std::vector<std::uint32_t> ids = {1999, 0, 7, 7};
  const auto vectors = service.GetVectors(ids);
  CHECK(vectors.size() == ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto row = reference.corpus().vector(ids[i]);
    CHECK(vectors[i] == std::vector<std::float32_t>(row.begin(), row.end()));
  }
  CHECK(service.GetVectors(std::vector<std::uint32_t>{}).empty());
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

void TestDefaultNprobe() {
  const auto path = TempDir() / "service_default.bin";
  (void)WriteIndex(path);
  CHECK(QueryService::Open(path).nprobe() == 7);  // round(2000^(1/4))
  CHECK(caracal::server::DefaultNprobe(1'000'000) == 32);
  CHECK(caracal::server::DefaultNprobe(10'000) == 10);
  CHECK(caracal::server::DefaultNprobe(1) == 1);
  CHECK(caracal::server::DefaultNprobe(0) == 1);
}

void TestNprobeClampedToListCount() {
  const auto path = TempDir() / "service_clamp.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 1000});
  CHECK(service.nprobe() == 20);
}

// Private steps 1 and 3 together, as the protocol runs them: one snapshot
// for the whole query; the centroid-distance step runs on it, then the
// client asks for shuffled labels through PIR, and the shares it and the
// server end up with add back (+-1 per value) to the real list behind each
// label.
void TestSelectSingleSharesTheShuffledList() {
  const auto path = TempDir() / "service_pir.bin";
  (void)WriteIndex(path);
  const QueryService service =
      QueryService::Open(path, {.nprobe = 4, .shuffle_seed = 9});

  // The query's snapshot carries its shuffle through every step.
  const caracal::server::snapshot::Snapshot snapshot = service.NewSnapshot();
  HeClient dist_client;
  const HeServer dist_server({}, dist_client.public_key_bytes());
  std::vector<seal::Ciphertext> enc_query;
  for (const std::uint32_t v :
       Quantize8(std::vector<std::float32_t>(16, 0.4F32))) {
    enc_query.push_back(dist_client.Encrypt(std::vector<std::uint64_t>{v}));
  }
  const auto table =
      service.CentroidDistanceShares(snapshot, dist_server, enc_query);
  CHECK(table.labels.size() == 20);

  // PIR keys for this session: the client's HE blocks make them, the
  // server's PIR module holds the public parts.
  const auto he_params = PirHeParams();
  HeClient pir_he0(he_params[0]);
  HeClient pir_he1(he_params[1]);
  const HeServer pir_server_he0(he_params[0], pir_he0.public_key_bytes());
  const HeServer pir_server_he1(he_params[1], pir_he1.public_key_bytes());
  PirClient client(service.pir_params(), pir_he0, pir_he1);
  const auto galois = client.GaloisKeysBytes();
  const PirServer server(service.pir_params(), pir_server_he0, pir_server_he1,
                         galois[0], galois[1]);

  CHECK(service.pir_params().num_elements == 20);
  const auto lists = snapshot.pack_lists();
  const std::size_t len = service.pir_params().element_coeffs;
  CHECK(lists.size() == 20 * len);

  constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;
  std::size_t shuffled = 0;
  for (const std::size_t label : {0UL, 7UL, 19UL}) {
    // The client sends only the encoded selector.
    const Answer answer =
        service.SelectSingle(server, snapshot, client.EncodeSelector(label));
    const auto client_share = client.DecodeReply(answer.for_client);
    const std::size_t real = snapshot.real_list_id(label);
    shuffled += (real != label);
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t sum =
          (client_share[i] + answer.server_shares[i]) % kT;
      const std::uint64_t want = lists[real * len + i];
      const std::uint64_t diff = (sum + kT - want) % kT;
      CHECK(std::min(diff, kT - diff) <= 1);
    }
  }
  CHECK(shuffled > 0);  // the labels really went through the shuffle

  // A PIR server made for other parameters is refused.
  const PirParams wrong{.num_elements = 19, .element_coeffs = len};
  PirClient wrong_client(wrong, pir_he0, pir_he1);
  const auto wrong_keys = wrong_client.GaloisKeysBytes();
  const PirServer wrong_server(wrong, pir_server_he0, pir_server_he1,
                               wrong_keys[0], wrong_keys[1]);
  CHECK(Throws<std::invalid_argument>([&] {
    (void)service.SelectSingle(wrong_server, snapshot,
                               wrong_client.EncodeSelector(0));
  }));
}

// The padding list's value at position `pos` of a point of `d` dims:
// zero coordinates, ID 0xFFFFFF and the largest norm, each byte 4b + 1.
std::uint32_t PaddingValue(std::size_t pos, std::size_t d) {
  using caracal::common::pir::PadValue;
  if (pos < d) {
    return PadValue(0);
  }
  if (pos < d + 3) {
    return PadValue(0xFF);
  }
  const std::uint64_t norm = caracal::common::util::MaxQuantizedDistance(d);
  return PadValue(
      static_cast<std::uint32_t>((norm >> (8 * (d + 5 - pos))) & 0xFF));
}

// Batch PIR: one selector per bucket, each asking for a label's cell or the
// bucket's padding cell. The shares add back (+-1 per value) to the real
// list behind the label under the snapshot's shuffle, or to the padding
// list.
void TestFetchListsAnswersEveryBucket() {
  const auto path = TempDir() / "service_batch.bin";
  (void)WriteIndex(path);
  const QueryService service =
      QueryService::Open(path, {.nprobe = 4, .shuffle_seed = 11});
  const caracal::common::pir::BucketLayout& layout = service.buckets();
  CHECK(layout.num_labels() == 20);
  CHECK(layout.batch_size() == 4);
  CHECK(layout.num_buckets() == 12);
  const PirParams params = service.bucket_pir_params();
  CHECK(params.num_elements == layout.capacity());
  CHECK(params.element_coeffs == service.pir_params().element_coeffs);

  const auto he_params = PirHeParams();
  HeClient pir_he0(he_params[0]);
  HeClient pir_he1(he_params[1]);
  const HeServer pir_server_he0(he_params[0], pir_he0.public_key_bytes());
  const HeServer pir_server_he1(he_params[1], pir_he1.public_key_bytes());
  PirClient client(params, pir_he0, pir_he1);
  const auto galois = client.GaloisKeysBytes();
  const PirServer server(params, pir_server_he0, pir_server_he1, galois[0],
                         galois[1]);

  // Even buckets ask for their last label, odd ones for their padding cell.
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
  CHECK(answers.size() == layout.num_buckets());

  const auto lists = snapshot.pack_lists();
  const std::size_t len = params.element_coeffs;
  constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    const auto share = client.DecodeReply(answers[b].for_client);
    const std::size_t real =
        padded[b] ? 0 : snapshot.real_list_id(layout.bucket(b).back());
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t sum = (share[i] + answers[b].server_shares[i]) % kT;
      const std::uint64_t want =
          padded[b] ? PaddingValue(i % (16 + 6), 16) : lists[real * len + i];
      const std::uint64_t diff = (sum + kT - want) % kT;
      CHECK(std::min(diff, kT - diff) <= 1);
    }
  }

  // One selector short, or a PIR server for the whole database.
  CHECK(Throws<std::invalid_argument>([&] {
    (void)service.FetchLists(server, snapshot, std::span(selectors).first(11),
                             2);
  }));
  PirClient whole_client(service.pir_params(), pir_he0, pir_he1);
  const auto whole_keys = whole_client.GaloisKeysBytes();
  const PirServer whole(service.pir_params(), pir_server_he0, pir_server_he1,
                        whole_keys[0], whole_keys[1]);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)service.FetchLists(whole, snapshot, selectors, 2); }));
}

void TestErrors() {
  const auto path = TempDir() / "service_errors.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path);

  const std::vector<std::float32_t> wrong_dims(3, 0.0F32);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)service.Search(wrong_dims, 5); }));
  const std::vector<std::float32_t> query(16, 0.5F32);
  CHECK(Throws<std::invalid_argument>([&] { (void)service.Search(query, 0); }));
  CHECK(Throws<std::out_of_range>(
      [&] { (void)service.GetVectors(std::vector<std::uint32_t>{2000}); }));

  CHECK(Throws<std::invalid_argument>(
      [&] { (void)QueryService::Open(path, {.nprobe = 0}); }));
  CHECK(Throws<std::runtime_error>(
      [] { (void)QueryService::Open(TempDir() / "missing.bin"); }));

  const auto junk = TempDir() / "junk.bin";
  {
    WriteIO out(junk);
    out.Write(std::vector<std::uint8_t>(64, 0xAB));
    out.Close();
  }
  CHECK(Throws<std::invalid_argument>([&] { (void)QueryService::Open(junk); }));
}

}  // namespace

int main() {
  TestOpen();
  TestSearchReturnsIdsMatchingTheIndex();
  TestGetVectorsReturnsRowsInOrder();
  TestSearchIsStableAcrossShuffles();
  TestDefaultNprobe();
  TestNprobeClampedToListCount();
  TestSelectSingleSharesTheShuffledList();
  TestFetchListsAnswersEveryBucket();
  TestErrors();
  std::puts("query_service_test: all checks passed");
  return 0;
}
