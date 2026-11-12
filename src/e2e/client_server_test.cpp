#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "src/client/client.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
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
using caracal::server::query::QueryServiceOptions;
using caracal::testing::Throws;
using namespace std::chrono_literals;

constexpr std::size_t kDims = 16;
constexpr std::size_t kVectors = 2000;
constexpr std::size_t kK = 10;

std::filesystem::path IndexPath() {
  return caracal::testing::TempDir() / "client_server.bin";
}

void WriteIndex() {
  const auto table_values = testing::UniformTable(kDims, kVectors);
  const server::index::Corpus table =
      server::testing::TempCorpus(kDims, table_values);
  server::index::WriteIndex(
      IndexPath(), server::index::KMeans({.num_clusters = 20}).fit(table),
      table, *common::quant::MakeQuantizer());
}

class Pair {
 public:
  explicit Pair(const std::filesystem::path& path,
                QueryServiceOptions options = {.nprobe = 4})
      : links_(testing::InMemoryLinkPair()),
        server_([this, path, options] {
          try {
            server::Server server(
                QueryService::Open(path, options),
                [path, options] { return QueryService::Open(path, options); },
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
  EXPECT(info.nprobe == 4);
  EXPECT(info.pir_element_size > 0);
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

void TestPrivateSearchMatchesPlaintext() {
  const auto contents = server::testing::ReadIndexContents(IndexPath());
  const auto table = testing::UniformTable(kDims, kVectors);
  const auto random = testing::UniformTable(kDims, 5, 71);
  std::vector<std::vector<std::float32_t>> queries;
  for (std::size_t q = 0; q < 5; ++q) {
    queries.emplace_back(random.begin() + q * kDims,
                         random.begin() + (q + 1) * kDims);
  }
  for (const std::size_t row : {0UL, 777UL, 1999UL}) {
    queries.emplace_back(table.begin() + row * kDims,
                         table.begin() + (row + 1) * kDims);
  }

  Pair pair(IndexPath());
  pair.client().Hello();
  std::size_t overlap = 0;
  for (std::size_t q = 0; q < queries.size(); ++q) {
    const std::vector<std::uint32_t> ids =
        pair.client().PrivateSearch(queries[q], kK);
    // The nearest list is never dropped, so a stored point found there wins.
    const auto nearest_list = server::testing::ReferenceSearch(
        contents.clusters, contents.corpus, queries[q], 1, kK);
    // Batch PIR may drop farther lists, so compare with the plaintext search
    // over the lists this search scanned: the nearest one and every list
    // holding a returned ID.
    std::vector<std::uint32_t> held = ids;
    held.push_back(nearest_list[0].id);
    auto scanned = contents.clusters;
    std::erase_if(scanned, [&](const auto& list) {
      return std::ranges::none_of(held, [&](std::uint32_t id) {
        return std::ranges::find(list.members(), id) != list.members().end();
      });
    });
    const auto expected = server::testing::ReferenceSearch(
        scanned, contents.corpus, queries[q], scanned.size(), kK);
    EXPECT(ids.size() == kK);
    std::vector<std::uint32_t> sorted = ids;
    std::ranges::sort(sorted);
    EXPECT(std::ranges::adjacent_find(sorted) == sorted.end());
    EXPECT(std::ranges::all_of(ids,
                               [](std::uint32_t id) { return id < kVectors; }));
    for (const auto& n : expected) {
      overlap += std::ranges::count(ids, n.id);
    }
    if (q >= 5 && nearest_list[0].distance == 0.0F32) {
      EXPECT(ids[0] == nearest_list[0].id);
    }
  }
  std::printf("private vs plaintext top-%zu overlap: %zu of %zu\n", kK, overlap,
              queries.size() * kK);
  EXPECT(overlap * 10 >= queries.size() * kK * 9);
}

// Few buckets, so lists get dropped: the search still returns k valid,
// distinct IDs and keeps the nearest list.
void TestSearchKeepsNearestList() {
  const auto contents = server::testing::ReadIndexContents(IndexPath());
  const auto table = testing::UniformTable(kDims, kVectors);
  Pair pair(IndexPath());
  pair.client().Hello();
  for (const std::size_t row : {0UL, 777UL, 1999UL}) {
    const std::vector<std::float32_t> query(table.begin() + row * kDims,
                                            table.begin() + (row + 1) * kDims);
    const std::vector<std::uint32_t> ids = pair.client().PrivateSearch(query, kK);
    EXPECT(ids.size() == kK);
    std::vector<std::uint32_t> sorted = ids;
    std::ranges::sort(sorted);
    EXPECT(std::ranges::adjacent_find(sorted) == sorted.end());
    EXPECT(std::ranges::all_of(ids,
                               [](std::uint32_t id) { return id < kVectors; }));
    const auto nearest_list = server::testing::ReferenceSearch(
        contents.clusters, contents.corpus, query, 1, kK);
    if (nearest_list[0].distance == 0.0F32) {
      EXPECT(ids[0] == nearest_list[0].id);
    }
  }
}

}  // namespace

int main() {
  WriteIndex();
  TestInfo();
  TestRequestSentBeforeServerStartsIsQueued();
  TestServerFailureUnblocksClient();
  TestPrivateSearchNeedsHello();
  TestLifecycleOrder();
  TestPrivateSearchMatchesPlaintext();
  TestSearchKeepsNearestList();
  std::puts("client_server_test: all checks passed");
  return 0;
}
