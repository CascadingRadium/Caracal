#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "src/client/client.hpp"
#include "src/client/pir/pir.hpp"
#include "src/common/io/read_io.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/index.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/pir/pir.hpp"
#include "src/server/query/service.hpp"
#include "src/server/server.hpp"
#include "src/testing/check.hpp"
#include "src/testing/padding.hpp"

namespace {

std::vector<std::uint32_t> Quantize(std::span<const std::float32_t> values) {
  return caracal::common::quant::MakeQuantizer()->Quantize(values);
}

using namespace caracal;
using namespace caracal::client;
using namespace caracal::common::protocol;
using namespace caracal::server;
using caracal::client::pir::kNoLabel;
using caracal::server::query::QueryService;
using namespace std::chrono_literals;

std::filesystem::path IndexPath() {
  return caracal::testing::TempDir() / "client_server.bin";
}

void WriteIndex() {
  const auto table_values = common::util::UniformTable(16, 2000);
  const server::index::Corpus table =
      server::index::Corpus::CreateTemp(16, table_values);
  server::index::WriteIndex(
      IndexPath(), server::index::KMeans({.num_clusters = 20}).fit(table),
      table, *common::quant::MakeQuantizer());
}

std::thread StartServer(Channel& channel, std::size_t& answered,
                        std::filesystem::path path) {
  return std::thread([&channel, &answered, path] {
    try {
      Server server(QueryService::Open(path, {.nprobe = 4}), channel);
      answered = server.Run();
    } catch (const std::exception&) {
      channel.Close();
    }
  });
}

void TestFullExchange() {
  const QueryService reference = QueryService::Open(IndexPath(), {.nprobe = 4});

  Channel channel;
  std::size_t answered = 0;
  std::thread server = StartServer(channel, answered, IndexPath());

  std::thread client_thread([&] {
    Client client(channel);

    const DatabaseInfo info = client.Info();
    EXPECT(info.dims == 16);
    EXPECT(info.num_vectors == 2000);
    EXPECT(info.num_lists == 20);
    EXPECT(info.nprobe == 4);

    const auto queries_values = common::util::UniformTable(16, 5, 11);

    const server::index::Corpus queries =
        server::index::Corpus::CreateTemp(16, queries_values);
    for (std::size_t q = 0; q < queries.size(); ++q) {
      EXPECT(client.Search(queries.vector(q), 10) ==
             reference.Search(queries.vector(q), 10));
    }

    const std::vector<std::uint32_t> ids = {3, 1999, 42};
    EXPECT(client.GetVectors(ids) == reference.GetVectors(ids));

    bool server_error = false;
    try {
      const std::vector<std::float32_t> wrong(3, 0.0F32);
      (void)client.Search(wrong, 5);
    } catch (const ServerError&) {
      server_error = true;
    }
    EXPECT(server_error);
    EXPECT(client.Info().dims == 16);

    client.Shutdown();
  });

  client_thread.join();
  server.join();
  EXPECT(answered == 10);
}

void TestRequestSentBeforeServerStartsIsQueued() {
  Channel channel;
  std::size_t answered = 0;
  std::size_t dims = 0;

  std::thread client_thread([&] {
    Client client(channel);
    dims = client.Info().dims;
    client.Shutdown();
  });
  std::this_thread::sleep_for(100ms);
  std::thread server = StartServer(channel, answered, IndexPath());

  client_thread.join();
  server.join();
  EXPECT(dims == 16);
  EXPECT(answered == 2);
}

void TestServerFailureUnblocksClient() {
  Channel channel;
  std::size_t answered = 0;
  std::thread server =
      StartServer(channel, answered, IndexPath().parent_path() / "missing.bin");

  bool closed = false;
  std::thread client_thread([&] {
    Client client(channel);
    try {
      (void)client.Info();
    } catch (const ChannelClosed&) {
      closed = true;
    }
  });

  client_thread.join();
  server.join();
  EXPECT(closed);
  EXPECT(answered == 0);
}

void TestPrivateCentroidDistances() {
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel);
  std::optional<PendingQuery> observed;
  server.set_query_observer([&](const PendingQuery& q) { observed = q; });
  std::size_t answered = 0;
  std::thread server_thread([&] { answered = server.Run(); });

  const auto queries_values = common::util::UniformTable(16, 1, 31);

  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(16, queries_values);
  CentroidShareTable table;
  bool rejected_without_key = false;
  std::thread client_thread([&] {
    Client client(channel);
    try {
      (void)client.CentroidDistanceShares(queries.vector(0));
    } catch (const ServerError&) {
      rejected_without_key = true;
    }
    (void)client.Hello();
    client.BeginQuery();
    table = client.CentroidDistanceShares(queries.vector(0));
    client.EndQuery();
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();

  EXPECT(rejected_without_key);
  EXPECT(answered == 7);
  EXPECT(table.labels.size() == 20);
  EXPECT(table.bytes_sent > 0 && table.bytes_received > 0);
  EXPECT(observed.has_value());

  const auto& pending = *observed;
  const server::index::Index index(IndexPath());

  const std::uint64_t t = std::uint64_t{1} << 24;
  const auto q8 = Quantize(queries.vector(0));
  std::size_t client_matches_truth = 0;
  for (std::size_t s = 0; s < 20; ++s) {
    EXPECT(table.labels[s] == s);
    const std::uint64_t got = (std::uint64_t{table.distance_shares[s]} +
                               pending.centroid_distance_shares[s]) &
                              (t - 1);
    const auto c8 = Quantize(index.centroid(pending.snapshot.real_list_id(s)));
    std::uint64_t want = 0;
    for (std::size_t j = 0; j < 16; ++j) {
      const std::int64_t diff = std::int64_t{q8[j]} - std::int64_t{c8[j]};
      want += static_cast<std::uint64_t>(diff * diff);
    }
    const std::uint64_t err = (got + t - want) % t;
    EXPECT(std::min(err, t - err) <= 2);
    client_matches_truth += (table.distance_shares[s] == want);
  }
  EXPECT(client_matches_truth == 0);
}

std::vector<std::uint64_t> PlainBinMin(const std::vector<std::uint64_t>& v,
                                       std::size_t bins) {
  std::vector<std::uint64_t> mins(bins, UINT64_MAX);
  for (std::size_t i = 0; i < v.size(); ++i) {
    mins[i % bins] = std::min(mins[i % bins], v[i]);
  }
  return mins;
}

void TestPrivateClusterSelection() {
  auto links = common::mpc::MakeInMemoryLinkPair("client_server_select");
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel,
                links[common::mpc::kServerRank]);
  std::optional<PendingQuery> observed;
  server.set_query_observer([&](const PendingQuery& q) { observed = q; });
  std::size_t answered = 0;
  std::thread server_thread([&] { answered = server.Run(); });

  const auto queries_values = common::util::UniformTable(16, 1, 41);

  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(16, queries_values);
  CentroidShareTable table;
  std::vector<std::uint32_t> selected;
  bool rejected_without_query = false;
  bool rejected_bad_params = false;
  std::thread client_thread([&] {
    Client client(channel, links[common::mpc::kClientRank]);
    (void)client.Hello();
    client.BeginQuery();
    try {
      (void)client.SelectClusters(CentroidShareTable{}, 4, 8);
    } catch (const ServerError&) {
      rejected_without_query = true;
    }
    table = client.CentroidDistanceShares(queries.vector(0));
    try {
      (void)client.SelectClusters(table, 8, 4);
    } catch (const ServerError&) {
      rejected_bad_params = true;
    }
    selected = client.SelectClusters(table, 4, 8);
    client.EndQuery();
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();

  EXPECT(rejected_without_query);
  EXPECT(rejected_bad_params);
  EXPECT(answered == 9);
  EXPECT(selected.size() == 4);
  EXPECT(observed.has_value());
  const auto& pending = *observed;
  EXPECT(pending.selected.has_value());

  const std::uint64_t t = std::uint64_t{1} << 24;
  std::vector<std::uint64_t> dist(20);
  for (std::size_t s = 0; s < 20; ++s) {
    dist[s] = (std::uint64_t{table.distance_shares[s]} +
               pending.centroid_distance_shares[s]) &
              (t - 1);
  }
  auto want = PlainBinMin(dist, 8);
  std::ranges::sort(want);
  want.resize(4);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT(selected[i] < 20);
    EXPECT(dist[selected[i]] == want[i]);
  }
}

void TestLifecycleOrder() {
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel);
  std::size_t answered = 0;
  std::thread server_thread([&] { answered = server.Run(); });

  const auto queries_values = common::util::UniformTable(16, 1, 51);

  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(16, queries_values);
  std::vector<std::string> not_refused;
  std::thread client_thread([&] {
    Client client(channel);
    const auto expect_refused = [&](const char* what, auto&& fn) {
      try {
        fn();
        not_refused.emplace_back(what);
      } catch (const ServerError&) {
      }
    };
    const auto distances = [&] {
      (void)client.CentroidDistanceShares(queries.vector(0));
    };

    expect_refused("BeginQuery before Hello", [&] { client.BeginQuery(); });
    expect_refused("Goodbye before Hello", [&] { client.Goodbye(); });
    expect_refused("distances before Hello", distances);
    (void)client.Hello();
    expect_refused("second Hello", [&] { (void)client.Hello(); });
    expect_refused("distances before BeginQuery", distances);
    expect_refused("EndQuery without a query", [&] { client.EndQuery(); });
    client.BeginQuery();
    expect_refused("second BeginQuery", [&] { client.BeginQuery(); });
    distances();
    expect_refused("second distances in one query", distances);
    expect_refused("FetchLists before SelectClusters", [&] {
      (void)client.FetchLists(std::vector<std::uint32_t>{0});
    });
    client.EndQuery();
    client.Goodbye();
    expect_refused("distances after Goodbye", distances);

    (void)client.Hello();
    client.BeginQuery();
    distances();
    client.EndQuery();
    client.Goodbye();
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();

  for (const auto& what : not_refused) {
    std::fprintf(stderr, "not refused: %s\n", what.c_str());
  }
  EXPECT(not_refused.empty());
}

void TestFetchSelectedListsByPir() {
  auto links = common::mpc::MakeInMemoryLinkPair("client_server_pir");
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel,
                links[common::mpc::kServerRank]);
  std::vector<PendingQuery> ended;
  server.set_query_observer([&](const PendingQuery& q) { ended.push_back(q); });
  std::size_t answered = 0;
  std::thread server_thread([&] { answered = server.Run(); });

  const auto queries_values = common::util::UniformTable(16, 1, 61);

  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(16, queries_values);
  std::array<std::vector<std::uint32_t>, 2> selected;
  std::array<FetchedLists, 2> fetched;
  std::size_t len = 0;
  std::size_t refused = 0;
  std::thread client_thread([&] {
    Client client(channel, links[common::mpc::kClientRank]);
    (void)client.Hello();
    len = client.pir_params().element_coeffs;
    for (std::size_t q = 0; q < 2; ++q) {
      client.BeginQuery();
      const CentroidShareTable table =
          client.CentroidDistanceShares(queries.vector(0));
      selected[q] = q == 0 ? client.SelectClusters(table, 4, 8)
                           : client.SelectClusters(table);
      try {
        std::vector<std::uint32_t> five = selected[q];
        std::uint32_t other = 0;
        while (std::ranges::count(five, other) > 0) {
          ++other;
        }
        five.push_back(other);
        (void)client.FetchLists(five);
      } catch (const std::invalid_argument&) {
        ++refused;
      }
      {
        channel.SendRequest(FetchListsRequest{.selectors = {{}}});
        refused +=
            std::holds_alternative<ErrorResponse>(channel.ReceiveResponse());
      }
      fetched[q] = client.FetchLists(selected[q]);
      try {
        (void)client.FetchLists(selected[q]);
      } catch (const ServerError&) {
        ++refused;
      }
      client.EndQuery();
    }
    client.Goodbye();
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();

  EXPECT(refused == 6);
  EXPECT(ended.size() == 2);

  const auto lists = ended[0].snapshot.pack_lists();
  EXPECT(lists == ended[1].snapshot.pack_lists());
  EXPECT(lists.size() == ended[0].snapshot.shape().num_lists * len);
  constexpr std::uint64_t kT = std::uint64_t{1} << common::pir::kPirPlainBits;
  const std::size_t buckets = common::pir::BucketLayout(20, 4).num_buckets();
  EXPECT(buckets == 12);
  for (std::size_t q = 0; q < 2; ++q) {
    EXPECT(selected[q].size() == 4);
    EXPECT(ended[q].list_shares.size() == buckets);
    const FetchedLists& mine = fetched[q];
    EXPECT(mine.bytes_sent > 0 && mine.bytes_received > 0);
    EXPECT(mine.shares.size() == buckets);
    EXPECT(mine.labels.size() == buckets);
    for (const std::uint32_t label : selected[q]) {
      EXPECT(std::ranges::count(mine.labels, label) == 1);
    }
    EXPECT(static_cast<std::size_t>(
               std::ranges::count(mine.labels, kNoLabel)) == buckets - 4);
    for (std::size_t b = 0; b < buckets; ++b) {
      EXPECT(mine.shares[b].size() == len);
      const bool padded = mine.labels[b] == kNoLabel;
      const std::size_t real =
          padded ? 0 : ended[q].snapshot.real_list_id(mine.labels[b]);
      for (std::size_t v = 0; v < len; ++v) {
        const std::uint64_t sum =
            (mine.shares[b][v] + ended[q].list_shares[b][v]) % kT;
        const std::uint64_t want =
            padded ? caracal::testing::PaddingValue(v % (16 + 6), 16)
                   : lists[real * len + v];
        const std::uint64_t diff = (sum + kT - want) % kT;
        EXPECT(std::min(diff, kT - diff) <= 1);
      }
    }
  }

  bool shuffles_differ = false;
  for (std::size_t s = 0; s < 20; ++s) {
    shuffles_differ |=
        ended[0].snapshot.real_list_id(s) != ended[1].snapshot.real_list_id(s);
  }
  EXPECT(shuffles_differ);
}

void TestNearestPoints() {
  const auto table_values = common::util::UniformTable(16, 2000);
  auto links = common::mpc::MakeInMemoryLinkPair("client_server_nearest");
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel,
                links[common::mpc::kServerRank]);
  std::vector<PendingQuery> ended;
  server.set_query_observer([&](const PendingQuery& q) { ended.push_back(q); });
  std::thread server_thread([&] { (void)server.Run(); });

  const auto fresh = common::util::UniformTable(16, 1, 77);
  const std::array<std::vector<std::float32_t>, 2> queries = {
      fresh, std::vector<std::float32_t>(table_values.begin() + 5 * 16,
                                         table_values.begin() + 6 * 16)};
  constexpr std::size_t kK = 10;
  std::array<std::vector<std::uint32_t>, 2> selected, nearest;
  std::vector<std::uint32_t> searched;
  std::size_t refused = 0;
  std::thread client_thread([&] {
    Client client(channel, links[common::mpc::kClientRank]);
    (void)client.Hello();
    for (std::size_t q = 0; q < 2; ++q) {
      client.BeginQuery();
      const CentroidShareTable table =
          client.CentroidDistanceShares(queries[q]);
      selected[q] = client.SelectClusters(table);
      const FetchedLists lists = client.FetchLists(selected[q]);
      try {
        (void)client.NearestPoints(lists, 100000);
      } catch (const ServerError&) {
        ++refused;
      }
      nearest[q] = client.NearestPoints(lists, kK);
      try {
        (void)client.NearestPoints(lists, kK);
      } catch (const ServerError&) {
        ++refused;
      }
      client.EndQuery();
    }
    searched = client.PrivateSearch(queries[1], kK);
    client.Goodbye();
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();
  EXPECT(refused == 4);
  EXPECT(ended.size() == 3);

  const std::size_t d = 16;
  const std::size_t width = d + 6;
  for (std::size_t q = 0; q < 2; ++q) {
    EXPECT(nearest[q].size() == kK);
    EXPECT(ended[q].nearest.has_value());
    const auto packed = ended[q].snapshot.pack_lists();
    const std::size_t len = packed.size() / ended[q].snapshot.shape().num_lists;
    const auto q8 = Quantize(queries[q]);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> plain;
    for (const std::uint32_t label : selected[q]) {
      const std::size_t real = ended[q].snapshot.real_list_id(label);
      for (std::size_t at = real * len; at < (real + 1) * len; at += width) {
        std::uint32_t id = 0, dist = 0;
        for (std::size_t b = 0; b < 3; ++b) {
          id = (id << 8) | (packed[at + d + b] >> 2);
        }
        if (id == 0xFFFFFF) {
          continue;
        }
        for (std::size_t i = 0; i < d; ++i) {
          const auto diff = static_cast<std::int64_t>(packed[at + i] >> 2) -
                            static_cast<std::int64_t>(q8[i]);
          dist += static_cast<std::uint32_t>(diff * diff);
        }
        plain.emplace_back(dist, id);
      }
    }
    std::ranges::sort(plain);
    for (std::size_t i = 0; i < kK; ++i) {
      const auto it =
          std::ranges::find(plain, nearest[q][i],
                            &std::pair<std::uint32_t, std::uint32_t>::second);
      EXPECT(it != plain.end());
      EXPECT(it->first + 4 >= plain[i].first &&
             it->first <= plain[i].first + 4);
    }
  }
  EXPECT(nearest[1][0] == 5);
  EXPECT(searched.size() == kK && searched[0] == 5);
}

}  // namespace

int main() {
  WriteIndex();
  TestFullExchange();
  TestRequestSentBeforeServerStartsIsQueued();
  TestServerFailureUnblocksClient();
  TestPrivateCentroidDistances();
  TestPrivateClusterSelection();
  TestLifecycleOrder();
  TestFetchSelectedListsByPir();
  TestNearestPoints();
  std::puts("client_server_test: all checks passed");
  return 0;
}
