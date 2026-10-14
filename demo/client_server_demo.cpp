#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numeric>
#include <optional>
#include <stdfloat>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "demo/demo_util.hpp"
#include "src/client/client.hpp"
#include "src/client/pir_client.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/util/quantize.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/index.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/pir_server.hpp"
#include "src/server/query_service.hpp"
#include "src/server/server.hpp"

namespace {

using namespace caracal;
using demo::Log;

constexpr std::size_t kK = 10;
constexpr std::size_t kNumQueries = 5;
struct Outcome {
  std::optional<client::CentroidShareTable> client_half;
  // Default selection: the server's nprobe, one bin per centroid.
  std::size_t nprobe = 0;
  std::size_t num_bins = 0;
  std::vector<std::uint32_t> selected_labels;
  std::optional<client::FetchedLists> fetched;
  std::size_t pir_element_size = 0;
  // Steps 6-8: the private result, and plaintext Search's for query 0.
  std::vector<std::uint32_t> nearest;
  std::vector<std::uint32_t> plain_search;
  std::optional<server::PendingQuery> server_half;
};

void ServerMain(common::protocol::Channel& channel,
                std::shared_ptr<yacl::link::Context> mpc_link,
                const std::filesystem::path& path, Outcome& outcome) {
  try {
    demo::Stopwatch open_time;
    server::Server server(server::QueryService::Open(path), channel,
                          std::move(mpc_link));
    Log("server", "opened %s in %.3f s serving\n", path.c_str(),
        open_time.Seconds());

    server.set_query_observer([&outcome](const server::PendingQuery& query) {
      outcome.server_half = query;
    });
    const std::size_t answered = server.Run();
    Log("server", "shutdown after answering %zu requests\n", answered);
  } catch (const std::exception& e) {
    Log("server", "failed: %s\n", e.what());
    channel.Close();  // never leave the client blocked
  }
}

std::string Ids(const std::vector<std::uint32_t>& ids) {
  std::string out;
  for (const auto id : ids) {
    out += ' ' + std::to_string(id);
  }
  return out;
}

void ClientMain(common::protocol::Channel& channel,
                std::shared_ptr<yacl::link::Context> mpc_link,
                Outcome& outcome) {
  try {
    client::Client client(channel,
                          std::move(mpc_link));  // makes a BFV key pair
    Log("client",
        "HE ready: BFV N=%zu, log2 q=%d, t=2^%zu, public key %zu bytes\n",
        client.he().poly_degree(), client.he().coeff_modulus_bits(),
        client.he().params().plain_bits, client.he().public_key_bytes().size());

    const common::protocol::DatabaseInfo info = client.Info();
    Log("client", "Info -> %zu vectors x %zu dims, %zu lists, nprobe %zu\n",
        info.num_vectors, info.dims, info.num_lists, info.nprobe);

    const auto query_values =
        common::util::UniformTable(info.dims, kNumQueries, /*seed=*/2026);
    const server::index::Corpus queries =
        server::index::Corpus::CreateTemp(info.dims, query_values);
    std::vector<std::uint32_t> first;
    for (std::size_t q = 0; q < queries.size(); ++q) {
      const auto ids = client.Search(queries.vector(q), kK);
      Log("client", "Search(query %zu, k=%zu) ->%s\n", q, kK, Ids(ids).c_str());
      if (q == 0) {
        first = ids;
        outcome.plain_search = ids;
      }
    }

    const std::vector<std::uint32_t> top3(first.begin(), first.begin() + 3);
    const auto vectors = client.GetVectors(top3);
    for (std::size_t i = 0; i < vectors.size(); ++i) {
      Log("client", "GetVectors -> id %u: [%.3f, %.3f, %.3f, ...]\n", top3[i],
          static_cast<double>(vectors[i][0]),
          static_cast<double>(vectors[i][1]),
          static_cast<double>(vectors[i][2]));
    }

    // ---- Session: the client's public keys, once.
    demo::Stopwatch hello_time;
    (void)client.Hello();
    outcome.pir_element_size = client.pir_params().element_coeffs;
    Log("client",
        "Hello -> sent the public keys (distance + 2 PIR layers with "
        "Galois keys) in %.3f s; PIR element = %zu values\n",
        hello_time.Seconds(), outcome.pir_element_size);

    // ---- One private query, under one fresh shuffle.
    client.BeginQuery();
    Log("client", "BeginQuery -> the server took a fresh snapshot\n");

    // ---- Private step 1 (Panther step 2): secret-shared centroid distances.
    demo::Stopwatch step_time;
    client::CentroidShareTable table =
        client.CentroidDistanceShares(queries.vector(0));
    Log("client",
        "CentroidDistanceShares(query 0) -> %zu rows in %.3f s, sent "
        "%.2f MB (%zu ciphertexts), received %.2f MB\n",
        table.labels.size(), step_time.Seconds(),
        static_cast<double>(table.bytes_sent) / 1e6, info.dims,
        static_cast<double>(table.bytes_received) / 1e6);
    for (std::size_t s = 0; s < 4; ++s) {
      Log("client",
          "  row %zu: label %u, my distance share %u (looks random)\n", s,
          table.labels[s], table.distance_shares[s]);
    }

    // ---- Private step 2 (Panther steps 3-4): secure approximate top-k.
    demo::Stopwatch select_time;
    outcome.nprobe = info.nprobe;
    outcome.num_bins = table.labels.size();
    outcome.selected_labels = client.SelectClusters(table);
    std::string labels;
    for (std::size_t i = 0;
         i < std::min<std::size_t>(8, outcome.selected_labels.size()); ++i) {
      labels += ' ' + std::to_string(outcome.selected_labels[i]);
    }
    Log("client",
        "SelectClusters(nprobe=%zu, bins=%zu) -> %zu shuffled labels "
        "in %.3f s:%s ...\n",
        outcome.nprobe, outcome.num_bins, outcome.selected_labels.size(),
        select_time.Seconds(), labels.c_str());
    outcome.client_half = std::move(table);

    // ---- Private step 3 (Panther step 5): fetch all selected lists by PIR.
    demo::Stopwatch pir_time;
    outcome.fetched = client.FetchLists(outcome.selected_labels,
                                        client::kDefaultFetchParallelism);
    Log("client",
        "FetchLists(%zu labels, %zu workers) -> by batch PIR, my shares of "
        "the lists in %zu buckets in %.3f s, sent %.2f MB, received %.2f "
        "MB\n",
        outcome.selected_labels.size(), client::kDefaultFetchParallelism,
        outcome.fetched->shares.size(), pir_time.Seconds(),
        static_cast<double>(outcome.fetched->bytes_sent) / 1e6,
        static_cast<double>(outcome.fetched->bytes_received) / 1e6);

    // ---- Private steps 4-5 (Panther steps 6-8): distances to the fetched
    // points, exact top-k, IDs opened to the client.
    demo::Stopwatch nearest_time;
    outcome.nearest = client.NearestPoints(*outcome.fetched, kK);
    Log("client", "NearestPoints(k=%zu) -> in %.3f s:%s\n", kK,
        nearest_time.Seconds(), Ids(outcome.nearest).c_str());
    client.EndQuery();
    Log("client", "EndQuery -> the server destroyed the snapshot and shares\n");

    // A bad request: the server answers with an error and keeps serving.
    try {
      const std::vector<std::float32_t> wrong(3, 0.0F32);
      (void)client.Search(wrong, kK);
    } catch (const client::ServerError& e) {
      Log("client", "Search(wrong dims) -> server error: %s\n", e.what());
    }

    client.Goodbye();
    Log("client", "Goodbye -> the server dropped the keys\n");
    client.Shutdown();
    Log("client", "server acknowledged shutdown\n");
  } catch (const std::exception& e) {
    Log("client", "failed: %s\n", e.what());
    channel.Close();
  }
}

void Verify(const Outcome& outcome, const std::filesystem::path& path) {
  if (!outcome.client_half || !outcome.server_half || !outcome.fetched) {
    Log("main", "no private-step output to verify\n");
    return;
  }
  const client::CentroidShareTable& c = *outcome.client_half;
  const server::PendingQuery& s = *outcome.server_half;
  const server::index::Index index(path);
  const auto query_values =
      common::util::UniformTable(index.dims(), kNumQueries, /*seed=*/2026);
  const server::index::Corpus queries =
      server::index::Corpus::CreateTemp(index.dims(), query_values);
  const auto q8 = common::util::Quantize8(queries.vector(0));
  const std::uint64_t t = std::uint64_t{1} << 24;

  const std::size_t m = c.labels.size();
  std::vector<std::uint64_t> got(m), want(m);
  std::uint64_t max_err = 0;
  for (std::size_t row = 0; row < m; ++row) {
    got[row] = (std::uint64_t{c.distance_shares[row]} +
                s.centroid_distance_shares[row]) &
               (t - 1);
    const auto c8 =
        common::util::Quantize8(index.centroid(s.snapshot.real_list_id(row)));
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
    std::partial_sort(
        idx.begin(), idx.begin() + kK, idx.end(),
        [&](std::size_t a, std::size_t b) { return d[a] < d[b]; });
    idx.resize(kK);
    std::ranges::sort(idx);
    return idx;
  };
  Log("main",
      "check (sees both halves): %zu rows, max |client + server - "
      "plaintext| = %llu, 10 nearest lists %s\n",
      m, static_cast<unsigned long long>(max_err),
      nearest(got) == nearest(want) ? "match" : "DIFFER");

  auto bin_min = [](const std::vector<std::uint64_t>& v, std::size_t bins) {
    std::vector<std::uint64_t> mins(bins, UINT64_MAX);
    for (std::size_t i = 0; i < v.size(); ++i) {
      mins[i % bins] = std::min(mins[i % bins], v[i]);
    }
    return mins;
  };
  const std::size_t nprobe = outcome.nprobe;
  // ApproxTopK: the nprobe smallest bin minima, smallest first (exact when
  // there is one bin per row).
  auto expected = bin_min(got, outcome.num_bins);
  std::ranges::sort(expected);
  expected.resize(nprobe);
  bool exact = outcome.selected_labels.size() == nprobe;
  for (std::size_t i = 0; exact && i < nprobe; ++i) {
    exact = got[outcome.selected_labels[i]] == expected[i];
  }
  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(
      order.begin(), order.begin() + nprobe, order.end(),
      [&](std::size_t a, std::size_t b) { return want[a] < want[b]; });
  std::size_t overlap = 0;
  for (std::size_t i = 0; i < nprobe; ++i) {
    overlap += std::ranges::count(outcome.selected_labels,
                                  static_cast<std::uint32_t>(order[i]));
  }
  Log("main",
      "check: selected labels %s the secure top-k of the bin minima; %zu "
      "of the true %zu nearest lists selected\n",
      exact ? "are exactly" : "are NOT", overlap, nprobe);
  const auto lists = s.snapshot.pack_lists();
  const std::size_t len = outcome.pir_element_size;
  const std::uint64_t pt = std::uint64_t{1} << common::pir::kPirPlainBits;
  std::uint64_t pir_max_err = 0;
  std::size_t pir_exact = 0;
  // A bucket the client placed no label in returns the padding list.
  std::vector<std::uint32_t> padding(len);
  server::index::PackList(
      server::index::Cluster(std::vector<std::float32_t>(index.dims()), {}),
      index.corpus(), len / common::pir::PackedPointValues(index.dims()),
      padding);
  const auto& fetched = outcome.fetched->shares;
  const auto& fetched_labels = outcome.fetched->labels;
  std::size_t padded = 0;
  for (std::size_t b = 0; b < fetched.size(); ++b) {
    const bool is_padding = fetched_labels[b] == client::kNoLabel;
    padded += is_padding;
    const std::uint32_t* want =
        is_padding
            ? padding.data()
            : lists.data() + s.snapshot.real_list_id(fetched_labels[b]) * len;
    for (std::size_t v = 0; v < len; ++v) {
      const std::uint64_t sum = (fetched[b][v] + s.list_shares[b][v]) % pt;
      const std::uint64_t err = (sum + pt - want[v]) % pt;
      pir_max_err = std::max(pir_max_err, std::min(err, pt - err));
      pir_exact += (err == 0);
    }
  }
  Log("main",
      "check: %zu buckets fetched by batch PIR (%zu padding), client + "
      "server = the real list behind each label, or the padding list, in "
      "%zu of %zu values, max error %llu\n",
      fetched.size(), padded, pir_exact, fetched.size() * len,
      static_cast<unsigned long long>(pir_max_err));

  // Steps 6-8 against plaintext: the k nearest real points of the fetched
  // lists by quantized distance (packed values are 4b + 1).
  const std::size_t d = index.dims();
  const std::size_t width = d + 6;
  std::vector<std::pair<std::uint64_t, std::uint32_t>> plain;
  for (const std::uint32_t label : outcome.selected_labels) {
    const std::size_t real = s.snapshot.real_list_id(label);
    for (std::size_t at = real * len; at < (real + 1) * len; at += width) {
      std::uint32_t id = 0;
      for (std::size_t b = 0; b < 3; ++b) {
        id = (id << 8) | (lists[at + d + b] >> 2);
      }
      if (id == 0xFFFFFF) {
        continue;
      }
      std::uint64_t dist = 0;
      for (std::size_t j = 0; j < d; ++j) {
        const std::int64_t diff =
            std::int64_t{lists[at + j] >> 2} - std::int64_t{q8[j]};
        dist += static_cast<std::uint64_t>(diff * diff);
      }
      plain.emplace_back(dist, id);
    }
  }
  std::ranges::sort(plain);
  std::size_t same = 0, in_search = 0;
  for (std::size_t i = 0; i < std::min(kK, plain.size()); ++i) {
    same += std::ranges::count(outcome.nearest, plain[i].second);
  }
  for (const std::uint32_t id : outcome.nearest) {
    in_search += std::ranges::count(outcome.plain_search, id);
  }
  Log("main",
      "check: NearestPoints returned %zu IDs; %zu of them are the plaintext "
      "%zu nearest of the %zu fetched points; %zu are in plaintext "
      "Search's top %zu\n",
      outcome.nearest.size(), same, kK, plain.size(), in_search, kK);
}

}  // namespace

int main(int argc, char** argv) {
  const auto path = demo::ResolvePath(argc, argv);

  common::protocol::Channel channel;  // requests and responses
  auto mpc_links =
      common::mpc::MakeInMemoryLinkPair();  // secure two-party computation
  Outcome outcome;
  Log("main", "starting server and client threads\n");
  std::thread server([&] {
    ServerMain(channel, mpc_links[common::mpc::kServerRank], path, outcome);
  });
  std::thread client([&] {
    ClientMain(channel, mpc_links[common::mpc::kClientRank], outcome);
  });

  client.join();
  server.join();
  Log("main", "both threads finished\n");
  Verify(outcome, path);
  return 0;
}
