// SPDX-License-Identifier: Apache-2.0
// Client/server over an in-process channel. The main thread creates the
// channel, starts a server thread (which owns the database) and a client
// thread (which only sends requests), and waits for both to finish.
//
//   bazel run -c opt //demo:build_index          # once, writes the index
//   bazel run -c opt //demo:client_server_demo -- [index_path]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numeric>
#include <optional>
#include <stdfloat>
#include <string>
#include <thread>
#include <vector>

#include "demo/demo_util.hpp"
#include "src/api/query_service.hpp"
#include "src/io/io.hpp"
#include "src/ivf/ivf_index.hpp"
#include "src/mpc/session.hpp"
#include "src/utils/quantize.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"
#include "src/rpc/channel.hpp"
#include "src/rpc/client.hpp"
#include "src/rpc/server.hpp"

namespace {

using namespace caracal;
using demo::Log;

constexpr std::size_t kK = 10;
constexpr std::size_t kNumQueries = 5;
constexpr std::size_t kNprobe = 32;   // lists to select (k of ApproxTopK)
constexpr std::size_t kNumBins = 64;  // stage-1 bins

// What each party ends up holding after the private step. Only main reads
// both, after the threads finish, to check the protocol; neither party ever
// sees the other's half.
struct Outcome {
  std::optional<rpc::CentroidShareTable> client_half;  // client thread writes
  std::vector<std::uint32_t> selected_labels;          // client thread writes
  std::optional<rpc::PendingQuery> server_half;        // server thread writes
};

void ServerMain(rpc::Channel& channel,
                std::shared_ptr<yacl::link::Context> mpc_link,
                const std::filesystem::path& path, Outcome& outcome) {
  try {
    demo::Stopwatch open_time;
    rpc::Server server(api::QueryService::Open(path, {.nprobe = 32}), channel,
                       std::move(mpc_link));
    Log("server", "opened %s in %.3f s (vectors mmapped: %s), serving\n",
        path.c_str(), open_time.Seconds(),
        server.service().vectors_mapped() ? "yes" : "no");

    const std::size_t answered = server.Run();
    Log("server", "shutdown after answering %zu requests\n", answered);
    outcome.server_half = server.pending();
  } catch (const std::exception& e) {
    Log("server", "failed: %s\n", e.what());
    channel.Close();  // never leave the client blocked
  }
}

std::string Ids(const std::vector<data::VectorId>& ids) {
  std::string out;
  for (const auto id : ids) {
    out += ' ' + std::to_string(id);
  }
  return out;
}

void ClientMain(rpc::Channel& channel,
                std::shared_ptr<yacl::link::Context> mpc_link, Outcome& outcome) {
  try {
    rpc::Client client(channel, std::move(mpc_link));  // makes a BFV key pair
    Log("client", "HE ready: BFV N=%zu, log2 q=%d, t=2^%zu, public key %zu bytes\n",
        client.he().poly_degree(), client.he().coeff_modulus_bits(),
        client.he().params().plain_bits, client.he().public_key_bytes().size());

    const rpc::DatabaseInfo info = client.Info();
    Log("client", "Info -> %zu vectors x %zu dims, %zu lists, nprobe %zu\n",
        info.num_vectors, info.dims, info.num_lists, info.nprobe);

    const data::VectorTable queries(
        data::VectorGenerator(info.dims, kNumQueries, /*seed=*/2026));
    std::vector<data::VectorId> first;
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto ids = client.Search(queries.row(q), kK);
      Log("client", "Search(query %zu, k=%zu) ->%s\n", q, kK, Ids(ids).c_str());
      if (q == 0) {
        first = ids;
      }
    }

    const std::vector<data::VectorId> top3(first.begin(), first.begin() + 3);
    const auto vectors = client.GetVectors(top3);
    for (std::size_t i = 0; i < vectors.size(); ++i) {
      Log("client", "GetVectors -> id %u: [%.3f, %.3f, %.3f, ...]\n", top3[i],
          static_cast<double>(vectors[i][0]), static_cast<double>(vectors[i][1]),
          static_cast<double>(vectors[i][2]));
    }

    // ---- Private step 1 (Panther step 2): secret-shared centroid distances.
    client.RegisterHeKey();
    Log("client", "RegisterHeKey -> sent the public key\n");
    demo::Stopwatch step_time;
    rpc::CentroidShareTable table = client.CentroidDistanceShares(queries.row(0));
    Log("client", "CentroidDistanceShares(query 0) -> %zu rows in %.3f s, sent "
        "%.2f MB (%zu ciphertexts), received %.2f MB\n",
        table.labels.size(), step_time.Seconds(),
        static_cast<double>(table.bytes_sent) / 1e6, info.dims,
        static_cast<double>(table.bytes_received) / 1e6);
    for (std::size_t s = 0; s < 4; ++s) {
      Log("client", "  row %zu: label %u, my distance share %u (looks random)\n",
          s, table.labels[s], table.distance_shares[s]);
    }

    // ---- Private step 2 (Panther steps 3-4): secure approximate top-k.
    demo::Stopwatch select_time;
    outcome.selected_labels = client.SelectClusters(table, kNprobe, kNumBins);
    std::string labels;
    for (std::size_t i = 0; i < 8; ++i) {
      labels += ' ' + std::to_string(outcome.selected_labels[i]);
    }
    Log("client", "SelectClusters(nprobe=%zu, bins=%zu) -> %zu shuffled labels "
        "in %.3f s:%s ...\n",
        kNprobe, kNumBins, outcome.selected_labels.size(), select_time.Seconds(),
        labels.c_str());
    outcome.client_half = std::move(table);

    // A bad request: the server answers with an error and keeps serving.
    try {
      const std::vector<std::float32_t> wrong(3, 0.0F32);
      (void)client.Search(wrong, kK);
    } catch (const rpc::ServerError& e) {
      Log("client", "Search(wrong dims) -> server error: %s\n", e.what());
    }

    client.Shutdown();
    Log("client", "server acknowledged shutdown\n");
  } catch (const std::exception& e) {
    Log("client", "failed: %s\n", e.what());
    channel.Close();
  }
}

// Combines both halves and compares with plaintext distances on the same
// 8-bit quantized values. A check of the protocol, not part of it.
void Verify(const Outcome& outcome, const std::filesystem::path& path) {
  if (!outcome.client_half || !outcome.server_half) {
    Log("main", "no private-step output to verify\n");
    return;
  }
  const rpc::CentroidShareTable& c = *outcome.client_half;
  const rpc::PendingQuery& s = *outcome.server_half;
  const ivf::IvfIndex index(io::IO::Read(path));
  const data::VectorTable queries(
      data::VectorGenerator(index.dims(), kNumQueries, /*seed=*/2026));
  const auto q8 = utils::Quantize8(queries.row(0));
  const std::uint64_t t = std::uint64_t{1} << 24;

  const std::size_t m = c.labels.size();
  std::vector<std::uint64_t> got(m), want(m);
  std::uint64_t max_err = 0;
  for (std::size_t row = 0; row < m; ++row) {
    got[row] = (std::uint64_t{c.distance_shares[row]} +
                s.centroid_distance_shares[row]) & (t - 1);
    const auto c8 = utils::Quantize8(index.centroid(s.snapshot.real_list_id(row)));
    want[row] = 0;
    for (std::size_t j = 0; j < q8.size(); ++j) {
      const std::int64_t diff = std::int64_t{q8[j]} - std::int64_t{c8[j]};
      want[row] += static_cast<std::uint64_t>(diff * diff);
    }
    const std::uint64_t err = (got[row] + t - want[row]) % t;
    max_err = std::max(max_err, std::min(err, t - err));
  }

  // Do the 10 nearest rows by reconstructed distance match plaintext?
  auto nearest = [&](const std::vector<std::uint64_t>& d) {
    std::vector<std::size_t> idx(m);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::partial_sort(idx.begin(), idx.begin() + kK, idx.end(),
                      [&](std::size_t a, std::size_t b) { return d[a] < d[b]; });
    idx.resize(kK);
    std::ranges::sort(idx);
    return idx;
  };
  Log("main", "check (sees both halves): %zu rows, max |client + server - "
      "plaintext| = %llu, 10 nearest lists %s\n",
      m, static_cast<unsigned long long>(max_err),
      nearest(got) == nearest(want) ? "match" : "DIFFER");

  // The selection must be exactly ApproxTopK's two-stage bin minimum over the
  // shared distances (item i -> bin i % bins).
  auto bin_min = [](const std::vector<std::uint64_t>& v, std::size_t bins) {
    std::vector<std::uint64_t> mins(bins, UINT64_MAX);
    for (std::size_t i = 0; i < v.size(); ++i) {
      mins[i % bins] = std::min(mins[i % bins], v[i]);
    }
    return mins;
  };
  const auto expected = bin_min(bin_min(got, kNumBins), kNprobe);
  bool exact = outcome.selected_labels.size() == kNprobe;
  for (std::size_t i = 0; exact && i < kNprobe; ++i) {
    exact = got[outcome.selected_labels[i]] == expected[i];
  }
  // How approximate: overlap with the true nprobe nearest lists.
  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + kNprobe, order.end(),
                    [&](std::size_t a, std::size_t b) { return want[a] < want[b]; });
  std::size_t overlap = 0;
  for (std::size_t i = 0; i < kNprobe; ++i) {
    overlap += std::ranges::count(outcome.selected_labels,
                                  static_cast<std::uint32_t>(order[i]));
  }
  Log("main", "check: selected labels %s the secure bin minima; %zu of the "
      "true %zu nearest lists selected (approximate top-k)\n",
      exact ? "are exactly" : "are NOT", overlap, kNprobe);
}

}  // namespace

int main(int argc, char** argv) {
  const auto path = demo::ResolvePath(argc, argv);

  rpc::Channel channel;                         // requests and responses
  auto mpc_links = mpc::MakeInMemoryLinkPair();  // secure two-party computation
  Outcome outcome;
  Log("main", "starting server and client threads\n");
  std::thread server([&] {
    ServerMain(channel, mpc_links[mpc::kServerRank], path, outcome);
  });
  std::thread client([&] {
    ClientMain(channel, mpc_links[mpc::kClientRank], outcome);
  });

  client.join();
  server.join();
  Log("main", "both threads finished\n");
  Verify(outcome, path);
  return 0;
}
