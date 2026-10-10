#include "src/api/query_service.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "seal/seal.h"
#include "src/algo/kmeans.hpp"
#include "src/index/corpus.hpp"
#include "src/index/index.hpp"
#include "src/index/io/index_write.hpp"
#include "src/io/write_io.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/snapshot/pir_layout.hpp"
#include "src/utils/he_client.hpp"
#include "src/utils/he_server.hpp"
#include "src/utils/quantize.hpp"
#include "src/utils/random.hpp"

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
using caracal::api::QueryService;
using caracal::index::Corpus;
using caracal::index::Index;
using caracal::io::WriteIO;
using caracal::pir::Answer;
using caracal::pir::kPirPlainBits;
using caracal::pir::PirClient;
using caracal::pir::PirHeParams;
using caracal::pir::PirParams;
using caracal::pir::PirServer;
using caracal::snapshot::PackLists;
using caracal::snapshot::PirLayout;
using caracal::utils::HeClient;
using caracal::utils::HeServer;
using caracal::utils::Quantize8;
using caracal::utils::UniformTable;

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
  caracal::index::WriteIndex(path, KMeans({.num_clusters = 20}).fit(table),
                             table);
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
    const auto expected = reference.search(caracal::query::ValidateQuery(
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
  const Index reference(WriteIndex(path));
  const QueryService service =
      QueryService::Open(path, {.nprobe = 4, .shuffle_seed = 9});

  // The query's snapshot carries its shuffle through every step.
  const caracal::snapshot::Snapshot snapshot = service.NewSnapshot();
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

  const PirLayout layout = service.pir_layout();
  CHECK(service.pir_params().num_elements == 20);
  CHECK(service.pir_params().element_coeffs == layout.element_values());
  const auto lists = PackLists(reference, layout);
  const std::size_t len = layout.element_values();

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
  TestNprobeClampedToListCount();
  TestSelectSingleSharesTheShuffledList();
  TestErrors();
  std::puts("query_service_test: all checks passed");
  return 0;
}
