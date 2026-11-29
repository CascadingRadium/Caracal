#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "src/client/client.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/pir/cuckoo_layout.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/list_buckets.hpp"
#include "src/server/query/service.hpp"
#include "src/server/server.hpp"
#include "src/server/testing/index_contents.hpp"
#include "src/server/testing/reference_search.hpp"
#include "src/server/testing/temp_corpus.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"
#include "src/testing/links.hpp"

namespace {

using namespace caracal;
using namespace caracal::common::protocol;
using caracal::client::Client;
using caracal::client::ServerError;
using caracal::server::query::QueryService;
using caracal::testing::Throws;
using namespace std::chrono_literals;

constexpr std::size_t kDims = 16;
constexpr std::size_t kVectors = 2000;
constexpr std::size_t kK = 10;
constexpr std::size_t kWideVectors = 200;

std::filesystem::path IndexPath() {
  return caracal::testing::TempDir() / "client_server.bin";
}

std::filesystem::path CuckooIndexPath() {
  return caracal::testing::TempDir() / "client_server_cuckoo.bin";
}

std::filesystem::path MaxDimsIndexPath() {
  return caracal::testing::TempDir() / "client_server_max_dims.bin";
}

void WriteIndexes() {
  const auto table_values = testing::UniformTable(kDims, kVectors);
  const server::index::Corpus table =
      server::testing::TempCorpus(kDims, table_values);
  const auto clusters = server::index::KMeans({.num_clusters = 20}).fit(table);
  server::index::WriteIndex(IndexPath(), clusters,
                            server::index::AssignBuckets(clusters), table,
                            *common::quant::MakeQuantizer());
  server::index::WriteIndex(CuckooIndexPath(), clusters, std::nullopt, table,
                            *common::quant::MakeQuantizer());

  constexpr std::size_t kWideDims = common::pir::kMaxDims;
  const auto wide_values = testing::UniformTable(kWideDims, kWideVectors);
  const server::index::Corpus wide =
      server::testing::TempCorpus(kWideDims, wide_values);
  const auto wide_clusters =
      server::index::KMeans({.num_clusters = 20}).fit(wide);
  server::index::WriteIndex(MaxDimsIndexPath(), wide_clusters,
                            server::index::AssignBuckets(wide_clusters), wide,
                            *common::quant::MakeQuantizer());
}

class Pair {
 public:
  explicit Pair(const std::filesystem::path& path)
      : links_(testing::InMemoryLinkPair()),
        server_([this, path] {
          try {
            server::Server server(
                QueryService::Open(path, {.nprobe = 4}),
                [path] { return QueryService::Open(path, {.nprobe = 4}); },
                channel_, links_[common::mpc::kServerRank]);
            server.Run();
          } catch (const std::exception&) {
            channel_.Close();
          }
        }),
        client_(channel_, links_[common::mpc::kClientRank]) {}
  ~Pair() {
    channel_.Close();
    server_.join();
  }
  Pair(const Pair&) = delete;
  Pair& operator=(const Pair&) = delete;

  [[nodiscard]] Client& client() noexcept { return client_; }
  [[nodiscard]] Channel& channel() noexcept { return channel_; }

 private:
  Channel channel_;
  std::array<std::shared_ptr<yacl::link::Context>, 2> links_;
  std::thread server_;
  Client client_;
};

bool Refused(Channel& channel, Request request) {
  channel.SendRequest(std::move(request));
  return std::holds_alternative<ErrorResponse>(channel.ReceiveResponse());
}

void TestInfo() {
  Pair pair(IndexPath());
  const DatabaseInfo info = pair.client().Info();
  EXPECT(info.dims == kDims);
  EXPECT(info.num_vectors == kVectors);
  EXPECT(info.num_lists == 20);
  EXPECT(info.num_buckets == 12);
  EXPECT(info.nprobe == 4);
  EXPECT(info.pir_element_size > 0);
  EXPECT(info.layout == common::pir::LayoutKind::kColoring);

  Pair cuckoo(CuckooIndexPath());
  const DatabaseInfo cuckoo_info = cuckoo.client().Info();
  EXPECT(cuckoo_info.layout == common::pir::LayoutKind::kCuckoo);
  EXPECT(cuckoo_info.nprobe == 4);
  EXPECT(cuckoo_info.num_buckets ==
         common::pir::CuckooLayout(20, 4).num_buckets());
}

void TestRequestSentBeforeServerStartsIsQueued() {
  const auto links = testing::InMemoryLinkPair();
  Channel channel;
  std::size_t dims = 0;
  std::thread client_thread([&] {
    Client client(channel, links[common::mpc::kClientRank]);
    dims = client.Info().dims;
    channel.Close();
  });
  std::this_thread::sleep_for(100ms);
  server::Server server(
      QueryService::Open(IndexPath(), {.nprobe = 4}),
      [] { return QueryService::Open(IndexPath(), {.nprobe = 4}); }, channel,
      links[common::mpc::kServerRank]);
  server.Run();
  client_thread.join();
  EXPECT(dims == kDims);
}

void TestServerFailureUnblocksClient() {
  Pair pair(IndexPath().parent_path() / "missing.bin");
  EXPECT(Throws<ChannelClosed>([&] { (void)pair.client().Info(); }));
}

void TestPrivateSearchNeedsHello() {
  Pair pair(IndexPath());
  const std::vector<std::float32_t> query(kDims, 0.5F32);
  EXPECT(Throws<std::logic_error>(
      [&] { (void)pair.client().PrivateSearch(query, kK); }));
}

void TestLifecycleOrder() {
  Pair pair(IndexPath());
  Channel& channel = pair.channel();
  EXPECT(Refused(channel, BeginQueryRequest{}));
  EXPECT(Refused(channel, CentroidDistancesRequest{}));
  EXPECT(Refused(channel, EndQueryRequest{}));

  pair.client().Hello();
  pair.client().Hello();
  EXPECT(Refused(channel, CentroidDistancesRequest{}));
  EXPECT(!Refused(channel, BeginQueryRequest{}));
  EXPECT(Throws<ServerError>([&] { pair.client().Hello(); }));
  EXPECT(Refused(channel, BeginQueryRequest{}));
  EXPECT(Refused(channel, SelectClustersRequest{.nprobe = 4, .num_bins = 20}));
  EXPECT(Refused(channel, FetchListsRequest{}));
  EXPECT(Refused(channel, NearestPointsRequest{kK}));
  EXPECT(Refused(channel, CentroidDistancesRequest{}));
  EXPECT(!Refused(channel, EndQueryRequest{}));
  EXPECT(Refused(channel, EndQueryRequest{}));

  const std::vector<std::float32_t> query(kDims, 0.5F32);
  EXPECT(pair.client().PrivateSearch(query, kK).size() == kK);
}

void TestPrivateSearchMatchesPlaintext(const std::filesystem::path& path,
                                       std::size_t dims, std::size_t vectors) {
  const auto contents = server::testing::ReadIndexContents(path);
  const auto table = testing::UniformTable(dims, vectors);
  const server::index::Corpus corpus = server::testing::TempCorpus(dims, table);
  const auto random = testing::UniformTable(dims, 5, 71);
  std::vector<std::vector<std::float32_t>> queries;
  for (std::size_t q = 0; q < 5; ++q) {
    queries.emplace_back(random.begin() + q * dims,
                         random.begin() + (q + 1) * dims);
  }
  for (const std::size_t row : {0UL, vectors * 777 / 2000, vectors - 1}) {
    queries.emplace_back(table.begin() + row * dims,
                         table.begin() + (row + 1) * dims);
  }

  Pair pair(path);
  pair.client().Hello();
  std::size_t overlap = 0;
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const std::vector<std::uint32_t> ids =
        pair.client().PrivateSearch(queries[q], kK);
    const auto expected =
        contents.buckets.has_value()
            ? server::testing::ReferenceSearch(contents.clusters,
                                               *contents.buckets, corpus,
                                               queries[q], 4, kK)
            : server::testing::ReferenceSearch(contents.clusters, corpus,
                                               queries[q], 4, kK);
    EXPECT(ids.size() == kK);
    std::vector<std::uint32_t> sorted = ids;
    std::ranges::sort(sorted);
    EXPECT(std::ranges::adjacent_find(sorted) == sorted.end());
    EXPECT(std::ranges::all_of(
        ids, [vectors](std::uint32_t id) { return id < vectors; }));
    for (const auto& n : expected) {
      overlap += std::ranges::count(ids, n.id);
    }
    if (q >= 5 && expected[0].distance == 0.0F32) {
      EXPECT(ids[0] == expected[0].id);
    }
  }
  std::printf("private vs plaintext top-%zu overlap: %zu of %zu\n", kK, overlap,
              queries.size() * kK);
  EXPECT(overlap * 10 >= queries.size() * kK * 9);
}

}  // namespace

int main() {
  WriteIndexes();
  TestInfo();
  TestRequestSentBeforeServerStartsIsQueued();
  TestServerFailureUnblocksClient();
  TestPrivateSearchNeedsHello();
  TestLifecycleOrder();
  TestPrivateSearchMatchesPlaintext(IndexPath(), kDims, kVectors);
  TestPrivateSearchMatchesPlaintext(CuckooIndexPath(), kDims, kVectors);
  TestPrivateSearchMatchesPlaintext(MaxDimsIndexPath(), common::pir::kMaxDims,
                                    kWideVectors);
  std::puts("client_server_test: all checks passed");
  return 0;
}
