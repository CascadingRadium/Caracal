#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "seal/seal.h"
#include "src/client/he/he.hpp"
#include "src/client/pir/pir.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/pir/cuckoo_layout.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/list_buckets.hpp"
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
using caracal::common::pir::CuckooLayout;
using caracal::common::pir::kPirPlainBits;
using caracal::common::pir::LayoutKind;
using caracal::common::pir::PirHeParams;
using caracal::common::pir::PirParams;
using caracal::server::he::HeServer;
using caracal::server::index::Cluster;
using caracal::server::index::Corpus;
using caracal::server::index::KMeans;
using caracal::server::pir::Answer;
using caracal::server::pir::PirServer;
using caracal::server::query::QueryService;
using caracal::server::testing::IndexContents;
using caracal::server::testing::ReadIndexContents;

const Corpus& Table() {
  static const Corpus table = caracal::server::testing::TempCorpus(
      16, caracal::testing::UniformTable(16, 2000));
  return table;
}

std::filesystem::path WriteIndex(const std::filesystem::path& path,
                                 bool colored = true) {
  const Corpus& table = Table();
  const auto clusters = KMeans({.num_clusters = 20}).fit(table);
  std::optional<caracal::server::index::ListBuckets> buckets;
  if (colored) {
    buckets.emplace(caracal::server::index::AssignBuckets(clusters));
  }
  caracal::server::index::WriteIndex(path, clusters, buckets, table,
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
  EXPECT(QueryService::Open(path).nprobe() == 4);
}

void TestNprobeClampedToListCount() {
  const auto path = TempDir() / "service_clamp.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 1000});
  EXPECT(service.nprobe() == 20);
}

constexpr std::size_t kPadding = static_cast<std::size_t>(-1);

std::vector<std::size_t> Fetch(const QueryService& service,
                               const PirServer& server, PirClient& client,
                               const caracal::server::snapshot::Snapshot& snap,
                               const IndexContents& reference,
                               const std::vector<std::size_t>& cells) {
  std::vector<caracal::common::pir::EncodedSelector> selectors;
  for (std::size_t b = 0; b < service.num_buckets(); ++b) {
    selectors.push_back(client.EncodeSelector(
        cells[b] == kPadding ? service.bucket_labels(b).size() : cells[b]));
  }
  const std::vector<Answer> answers =
      service.FetchLists(server, snap, selectors);
  EXPECT(answers.size() == service.num_buckets());

  const std::size_t len = service.bucket_pir_params().element_coeffs;
  constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;
  std::vector<std::size_t> fetched;
  for (std::size_t b = 0; b < service.num_buckets(); ++b) {
    const auto share = client.DecodeReply(answers[b].for_client);
    std::vector<std::uint32_t> values(len);
    for (std::size_t i = 0; i < len; ++i) {
      values[i] = static_cast<std::uint32_t>(
          (share[i] + answers[b].server_shares[i]) % kT);
    }
    std::vector<std::uint32_t> want(len);
    if (cells[b] == kPadding) {
      for (std::size_t i = 0; i < len; ++i) {
        want[i] = caracal::testing::PaddingValue(i % (16 + 7), 16);
      }
      fetched.push_back(kPadding);
    } else {
      const std::size_t real = ListWithMembers(reference.clusters, values);
      EXPECT(real < reference.clusters.size());
      caracal::server::index::PackList(
          reference.clusters[real], Table(),
          *caracal::common::quant::MakeQuantizer(),
          caracal::server::index::PaddedListSize(reference.clusters), want);
      fetched.push_back(real);
    }
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t diff = (values[i] + kT - want[i]) % kT;
      EXPECT(std::min(diff, kT - diff) <= 1);
    }
  }
  return fetched;
}

void TestFetchListsAnswersEveryBucket() {
  const auto path = TempDir() / "service_batch.bin";
  const IndexContents reference = ReadIndexContents(WriteIndex(path));
  const QueryService service = QueryService::Open(path);
  EXPECT(service.layout() == LayoutKind::kColoring);
  const caracal::common::pir::BucketLayout& layout =
      reference.buckets->layout();
  EXPECT(layout.num_lists() == 20);
  EXPECT(layout.num_buckets() == 12);
  EXPECT(layout.num_buckets() == CuckooLayout(20, 4).num_buckets());
  EXPECT(layout.capacity() == 3);
  EXPECT(service.num_buckets() == 12);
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
  const auto pick = [&](std::size_t first, std::size_t third) {
    std::vector<std::size_t> cells(layout.num_buckets(), kPadding);
    cells[0] = first;
    cells[2] = third;
    return cells;
  };
  std::vector<std::set<std::size_t>> seen(layout.num_buckets());
  for (std::size_t c = 0; c < layout.bucket_size(0); ++c) {
    const std::vector<std::size_t> fetched =
        Fetch(service, server, client, snapshot, reference,
              pick(c, layout.bucket_size(2) - 1 - c));
    EXPECT(fetched[1] == kPadding && fetched[3] == kPadding);
    EXPECT(seen[0].insert(fetched[0]).second);
    EXPECT(seen[2].insert(fetched[2]).second);
  }
  std::set<std::size_t> real_buckets;
  for (const std::size_t fake : {0UL, 2UL}) {
    const std::size_t real =
        reference.buckets->bucket_of()[*seen[fake].begin()];
    const auto lists = reference.buckets->lists(real);
    EXPECT(seen[fake] == std::set<std::size_t>(lists.begin(), lists.end()));
    EXPECT(real_buckets.insert(real).second);
  }

  std::set<std::size_t> first_cells;
  for (int trial = 0; trial < 24; ++trial) {
    const auto fresh = service.NewSnapshot();
    first_cells.insert(Fetch(service, server, client, fresh, reference,
                             pick(0, kPadding))[0]);
  }
  EXPECT(first_cells.size() > 1);

  std::vector<caracal::common::pir::EncodedSelector> selectors;
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    selectors.push_back(client.EncodeSelector(layout.padding_cell(b)));
  }
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)service.FetchLists(server, snapshot, std::span(selectors).first(3));
  }));
  PirClient whole_client(service.pir_params(), pir_he0, pir_he1);
  const auto whole_keys = whole_client.GaloisKeysBytes();
  const PirServer whole(service.pir_params(), pir_server_he0, pir_server_he1,
                        whole_keys[0], whole_keys[1]);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)service.FetchLists(whole, snapshot, selectors); }));
}

void TestNprobeOverride() {
  const auto path = TempDir() / "service_override.bin";
  (void)WriteIndex(path);
  const QueryService service = QueryService::Open(path, {.nprobe = 7});
  EXPECT(service.nprobe() == 7);
  EXPECT(service.num_buckets() == 12);
}

void TestCuckooIndex() {
  const auto path = TempDir() / "service_cuckoo.bin";
  const IndexContents reference = ReadIndexContents(WriteIndex(path, false));
  EXPECT(!reference.buckets.has_value());
  const QueryService service = QueryService::Open(path);
  EXPECT(service.layout() == LayoutKind::kCuckoo);
  EXPECT(service.nprobe() == 4);
  const CuckooLayout layout(20, 4);
  EXPECT(service.num_buckets() == layout.num_buckets());
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    EXPECT(std::ranges::equal(service.bucket_labels(b), layout.bucket(b)));
  }
  const PirParams params = service.bucket_pir_params();
  EXPECT(params.num_elements == layout.capacity());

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
  std::vector<std::size_t> cells(layout.num_buckets(), kPadding);
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    if (!layout.bucket(b).empty()) {
      cells[b] = layout.bucket(b).size() - 1;
    }
  }
  const std::vector<std::size_t> fetched =
      Fetch(service, server, client, snapshot, reference, cells);
  for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
    EXPECT((cells[b] == kPadding) == (fetched[b] == kPadding));
  }

  const QueryService wider = QueryService::Open(path, {.nprobe = 7});
  EXPECT(wider.num_buckets() == CuckooLayout(20, 7).num_buckets());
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
  TestNprobeOverride();
  TestCuckooIndex();
  TestErrors();
  std::puts("query_service_test: all checks passed");
  return 0;
}
