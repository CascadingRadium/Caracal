// SPDX-License-Identifier: Apache-2.0
// Client and Server on separate threads, talking only through a Channel.

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <utility>
#include <vector>

#include "src/algo/kmeans.hpp"
#include "src/rpc/channel.hpp"
#include "src/rpc/client.hpp"
#include "src/api/query_service.hpp"
#include "src/rpc/server.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"
#include "src/io/io.hpp"
#include "src/mpc/session.hpp"
#include "src/utils/quantize.hpp"
#include "src/ivf/ivf_index.hpp"

namespace {

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,         \
                   __LINE__, #cond);                                      \
      std::exit(1);                                                       \
    }                                                                     \
  } while (false)

using namespace caracal;
using namespace caracal::rpc;
using caracal::api::QueryService;
using namespace std::chrono_literals;

std::filesystem::path IndexPath() {
  const char* dir = std::getenv("TEST_TMPDIR");
  const auto base = dir != nullptr ? std::filesystem::path(dir)
                                   : std::filesystem::temp_directory_path();
  return base / "client_server.bin";
}

void WriteIndex() {
  data::VectorTable table(data::VectorGenerator(16, 2000));
  auto clusters = algo::KMeans({.num_clusters = 20}).fit(table);
  const ivf::IvfIndex index(std::move(clusters), std::move(table));
  io::IO::Write(IndexPath(), index.serialize());
}

// Starts a server thread over `channel`. Returns the thread; its answer count
// lands in `answered`. On failure it closes the channel, like a real server.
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
  // Reference answers, straight from the API layer.
  const QueryService reference = QueryService::Open(IndexPath(), {.nprobe = 4});

  Channel channel;
  std::size_t answered = 0;
  std::thread server = StartServer(channel, answered, IndexPath());

  std::thread client_thread([&] {
    Client client(channel);

    const DatabaseInfo info = client.Info();
    CHECK(info.dims == 16);
    CHECK(info.num_vectors == 2000);
    CHECK(info.num_lists == 20);
    CHECK(info.nprobe == 4);

    const data::VectorTable queries(data::VectorGenerator(16, 5, 11));
    for (std::size_t q = 0; q < queries.size(); ++q) {
      CHECK(client.Search(queries.row(q), 10) ==
            reference.Search(queries.row(q), 10));
    }

    const std::vector<data::VectorId> ids = {3, 1999, 42};
    CHECK(client.GetVectors(ids) == reference.GetVectors(ids));

    // A bad request comes back as ServerError; the server keeps serving.
    bool server_error = false;
    try {
      const std::vector<std::float32_t> wrong(3, 0.0F32);
      (void)client.Search(wrong, 5);
    } catch (const ServerError&) {
      server_error = true;
    }
    CHECK(server_error);
    CHECK(client.Info().dims == 16);

    client.Shutdown();
  });

  client_thread.join();
  server.join();
  // Info + 5 searches + GetVectors + bad search + Info + Shutdown.
  CHECK(answered == 10);
}

void TestRequestSentBeforeServerStartsIsQueued() {
  Channel channel;
  std::size_t answered = 0;
  std::size_t dims = 0;

  std::thread client_thread([&] {
    Client client(channel);
    dims = client.Info().dims;  // blocks until the server comes up
    client.Shutdown();
  });
  std::this_thread::sleep_for(100ms);
  std::thread server = StartServer(channel, answered, IndexPath());

  client_thread.join();
  server.join();
  CHECK(dims == 16);
  CHECK(answered == 2);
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
  CHECK(closed);
  CHECK(answered == 0);
}

// Private step 1 end to end: the client gets its half of the share table,
// the server keeps the other half; together (only here, in the test) they
// give the quantized squared distance of every list, +-2.
void TestPrivateCentroidDistances() {
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel);
  std::size_t answered = 0;
  std::thread server_thread([&] { answered = server.Run(); });

  const data::VectorTable queries(data::VectorGenerator(16, 1, 31));
  CentroidShareTable table;
  bool rejected_without_key = false;
  std::thread client_thread([&] {
    Client client(channel);
    try {
      (void)client.CentroidDistanceShares(queries.row(0));
    } catch (const ServerError&) {
      rejected_without_key = true;
    }
    client.RegisterHeKey();
    table = client.CentroidDistanceShares(queries.row(0));
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();

  CHECK(rejected_without_key);
  CHECK(answered == 4);  // failed attempt, register, distances, shutdown
  CHECK(table.labels.size() == 20);
  CHECK(table.bytes_sent > 0 && table.bytes_received > 0);
  CHECK(server.pending().has_value());

  const auto& pending = *server.pending();
  // The same index file the server opened, to compute plaintext answers.
  const ivf::IvfIndex index(io::IO::Read(IndexPath()));

  const std::uint64_t t = std::uint64_t{1} << 24;
  const auto q8 = utils::Quantize8(queries.row(0));
  std::size_t client_matches_truth = 0;
  for (std::size_t s = 0; s < 20; ++s) {
    CHECK(table.labels[s] == s);
    const std::uint64_t got =
        (std::uint64_t{table.distance_shares[s]} +
         pending.centroid_distance_shares[s]) & (t - 1);
    const auto c8 = utils::Quantize8(index.centroid(pending.snapshot.real_list_id(s)));
    std::uint64_t want = 0;
    for (std::size_t j = 0; j < 16; ++j) {
      const std::int64_t diff = std::int64_t{q8[j]} - std::int64_t{c8[j]};
      want += static_cast<std::uint64_t>(diff * diff);
    }
    const std::uint64_t err = (got + t - want) % t;
    CHECK(std::min(err, t - err) <= 2);
    client_matches_truth += (table.distance_shares[s] == want);
  }
  CHECK(client_matches_truth == 0);  // the client's share alone is masked
}

// Plaintext replay of ApproxTopK's bin layout (item i -> bin i % bins) for
// checking: the minimum of each bin.
std::vector<std::uint64_t> PlainBinMin(const std::vector<std::uint64_t>& v,
                                       std::size_t bins) {
  std::vector<std::uint64_t> mins(bins, UINT64_MAX);
  for (std::size_t i = 0; i < v.size(); ++i) {
    mins[i % bins] = std::min(mins[i % bins], v[i]);
  }
  return mins;
}

// Private steps 1 and 2: centroid distance shares, then secure approximate
// top-k over them. The client gets nprobe labels; only the test sees both
// halves, to check them.
void TestPrivateClusterSelection() {
  auto links = mpc::MakeInMemoryLinkPair("client_server_select");
  Channel channel;
  Server server(QueryService::Open(IndexPath(), {.nprobe = 4}), channel,
                links[mpc::kServerRank]);
  std::size_t answered = 0;
  std::thread server_thread([&] { answered = server.Run(); });

  const data::VectorTable queries(data::VectorGenerator(16, 1, 41));
  CentroidShareTable table;
  std::vector<std::uint32_t> selected;
  bool rejected_without_query = false;
  bool rejected_bad_params = false;
  std::thread client_thread([&] {
    Client client(channel, links[mpc::kClientRank]);
    client.RegisterHeKey();
    try {  // no pending query yet: rejected before any MPC starts
      (void)client.SelectClusters(CentroidShareTable{}, 4, 8);
    } catch (const ServerError&) {
      rejected_without_query = true;
    }
    table = client.CentroidDistanceShares(queries.row(0));
    try {
      (void)client.SelectClusters(table, 8, 4);  // num_bins < nprobe
    } catch (const ServerError&) {
      rejected_bad_params = true;
    }
    selected = client.SelectClusters(table, /*nprobe=*/4, /*num_bins=*/8);
    client.Shutdown();
  });
  client_thread.join();
  server_thread.join();

  CHECK(rejected_without_query);
  CHECK(rejected_bad_params);
  CHECK(answered == 6);
  CHECK(selected.size() == 4);
  const auto& pending = *server.pending();
  CHECK(pending.selected.has_value());

  // Reconstructed distances (both halves), then the expected selection.
  const std::uint64_t t = std::uint64_t{1} << 24;
  std::vector<std::uint64_t> dist(20);
  for (std::size_t s = 0; s < 20; ++s) {
    dist[s] = (std::uint64_t{table.distance_shares[s]} +
               pending.centroid_distance_shares[s]) & (t - 1);
  }
  const auto want = PlainBinMin(PlainBinMin(dist, 8), 4);
  for (std::size_t i = 0; i < 4; ++i) {
    CHECK(selected[i] < 20);
    CHECK(dist[selected[i]] == want[i]);
  }
}

}  // namespace

int main() {
  WriteIndex();
  TestFullExchange();
  TestRequestSentBeforeServerStartsIsQueued();
  TestServerFailureUnblocksClient();
  TestPrivateCentroidDistances();
  TestPrivateClusterSelection();
  std::puts("client_server_test: all checks passed");
  return 0;
}
