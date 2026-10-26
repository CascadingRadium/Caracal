#include <algorithm>
#include <atomic>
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
#include "src/client/pir/pir.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/util/quantize.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/index.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/pir/pir.hpp"
#include "src/server/query/service.hpp"
#include "src/server/server.hpp"

namespace {

using namespace caracal;
using demo::Log;

constexpr std::size_t kK = 10;
constexpr std::size_t kNumQueries = 5;
constexpr double kNone = -1.0;

struct Stage {
  const char* name;
  double seconds;
  double sent_mb;
  double received_mb;
};

struct Outcome {
  std::atomic<bool> capture{false};
  std::vector<Stage> stages;
  std::size_t agree = 0;
  std::size_t compared = 0;
  double private_seconds = 0;
  double plain_seconds = 0;
  std::optional<client::CentroidShareTable> client_half;
  std::size_t nprobe = 0;
  std::size_t num_bins = 0;
  std::vector<std::uint32_t> selected_labels;
  std::optional<client::FetchedLists> fetched;
  std::size_t pir_element_size = 0;
  std::vector<std::uint32_t> nearest;
  std::vector<std::uint32_t> plain_search;
  std::optional<server::PendingQuery> server_half;
};

void ServerMain(common::protocol::Channel& channel,
                std::shared_ptr<yacl::link::Context> mpc_link,
                const std::filesystem::path& path, Outcome& outcome) {
  try {
    demo::Stopwatch open_time;
    server::Server server(server::query::QueryService::Open(path), channel,
                          std::move(mpc_link));
    Log("server", "opened %s in %.3f s serving\n", path.c_str(),
        open_time.Seconds());

    server.set_query_observer([&outcome](const server::PendingQuery& query) {
      if (outcome.capture) {
        outcome.server_half = query;
      }
    });
    const std::size_t answered = server.Run();
    Log("server", "shutdown after answering %zu requests\n", answered);
  } catch (const std::exception& e) {
    Log("server", "failed: %s\n", e.what());
    channel.Close();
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
    client::Client client(channel, std::move(mpc_link));
    demo::Banner("1. Setup");
    Log("client",
        "HE ready: BFV N=%zu, log2 q=%d, t=2^%zu, public key %zu bytes\n",
        client.he().poly_degree(), client.he().coeff_modulus_bits(),
        client.he().params().plain_bits, client.he().public_key_bytes().size());

    const common::protocol::DatabaseInfo info = client.Info();
    Log("client", "Info -> %zu vectors x %zu dims, %zu lists, nprobe %zu\n",
        info.num_vectors, info.dims, info.num_lists, info.nprobe);

    const auto query_values =
        common::util::UniformTable(info.dims, kNumQueries, 2026);
    const server::index::Corpus queries =
        server::index::Corpus::CreateTemp(info.dims, query_values);
    demo::Banner("2. Plaintext APIs (the baseline to compare against)");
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

    demo::Banner("3. Private session");
    demo::Stopwatch hello_time;
    (void)client.Hello();
    outcome.pir_element_size = client.pir_params().element_coeffs;
    Log("client",
        "Hello -> sent the public keys (distance + 2 PIR layers with "
        "Galois keys) in %.3f s; PIR element = %zu values\n",
        hello_time.Seconds(), outcome.pir_element_size);

    demo::Stopwatch warm_time;
    (void)client.PrivateSearch(queries.vector(0), kK);
    Log("client",
        "warm-up private query in %.3f s (one-time MPC and OT setup, not "
        "counted below)\n",
        warm_time.Seconds());

    demo::Banner("4. One private query, step by step");
    outcome.capture = true;
    client.BeginQuery();
    Log("client", "BeginQuery -> the server took a fresh snapshot\n");

    demo::Stopwatch step_time;
    client::CentroidShareTable table =
        client.CentroidDistanceShares(queries.vector(0));
    Log("client",
        "CentroidDistanceShares(query 0) -> %zu rows in %.3f s, sent "
        "%.2f MB (%zu ciphertexts), received %.2f MB\n",
        table.labels.size(), step_time.Seconds(),
        static_cast<double>(table.bytes_sent) / 1e6, info.dims,
        static_cast<double>(table.bytes_received) / 1e6);
    outcome.stages.push_back({"2  centroid distances (HE + H2A)",
                              step_time.Seconds(),
                              static_cast<double>(table.bytes_sent) / 1e6,
                              static_cast<double>(table.bytes_received) / 1e6});
    for (std::size_t s = 0; s < 4; ++s) {
      Log("client",
          "  row %zu: label %u, my distance share %u (looks random)\n", s,
          table.labels[s], table.distance_shares[s]);
    }

    demo::Stopwatch select_time;
    outcome.nprobe = info.nprobe;
    outcome.num_bins = std::min(
        table.labels.size(), info.nprobe * client::kApproxTopKBinsPerCluster);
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
    outcome.stages.push_back({"3  select clusters (ApproxTopK)",
                              select_time.Seconds(), kNone, kNone});
    outcome.client_half = std::move(table);

    demo::Stopwatch pir_time;
    outcome.fetched = client.FetchLists(outcome.selected_labels);
    Log("client",
        "FetchLists(%zu labels) -> by batch PIR, my shares of "
        "the lists in %zu buckets in %.3f s, sent %.2f MB, received %.2f "
        "MB\n",
        outcome.selected_labels.size(), outcome.fetched->shares.size(),
        pir_time.Seconds(),
        static_cast<double>(outcome.fetched->bytes_sent) / 1e6,
        static_cast<double>(outcome.fetched->bytes_received) / 1e6);

    outcome.stages.push_back(
        {"5  fetch lists (batch PIR)", pir_time.Seconds(),
         static_cast<double>(outcome.fetched->bytes_sent) / 1e6,
         static_cast<double>(outcome.fetched->bytes_received) / 1e6});

    demo::Stopwatch nearest_time;
    outcome.nearest = client.NearestPoints(*outcome.fetched, kK);
    Log("client", "NearestPoints(k=%zu) -> in %.3f s:%s\n", kK,
        nearest_time.Seconds(), Ids(outcome.nearest).c_str());
    outcome.stages.push_back({"6-8  distances + top-k + reveal",
                              nearest_time.Seconds(), kNone, kNone});
    client.EndQuery();
    outcome.capture = false;
    Log("client", "EndQuery -> the server destroyed the snapshot and shares\n");

    demo::Banner("5. Private search vs plaintext search");
    for (std::size_t q = 0; q < queries.size(); ++q) {
      demo::Stopwatch private_time;
      const auto secure = client.PrivateSearch(queries.vector(q), kK);
      const double private_s = private_time.Seconds();
      demo::Stopwatch plain_time;
      const auto plain = client.Search(queries.vector(q), kK);
      const double plain_s = plain_time.Seconds();
      std::size_t same = 0;
      for (const std::uint32_t id : secure) {
        same += std::ranges::count(plain, id);
      }
      outcome.agree += same;
      outcome.compared += kK;
      outcome.private_seconds += private_s;
      outcome.plain_seconds += plain_s;
      Log("client",
          "query %zu: private %.3f s, plaintext %.4f s, %zu of %zu IDs "
          "agree%s\n",
          q, private_s, plain_s, same, kK, same == kK ? "" : "  <-- differs");
    }

    demo::Banner("6. Teardown and error handling");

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

bool Verify(const Outcome& outcome, const std::filesystem::path& path) {
  if (!outcome.client_half || !outcome.server_half || !outcome.fetched) {
    demo::Check(false, "no private-step output to verify\n");
    return false;
  }
  bool ok = true;
  const client::CentroidShareTable& c = *outcome.client_half;
  const server::PendingQuery& s = *outcome.server_half;
  const server::index::Index index(path);
  const auto query_values =
      common::util::UniformTable(index.dims(), kNumQueries, 2026);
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
  ok &= demo::Check(
      max_err <= 2 && nearest(got) == nearest(want),
      "step 2: %zu centroid distances, client + server share = plaintext "
      "within H2A's +-2 (max error %llu), same 10 nearest lists\n",
      m, static_cast<unsigned long long>(max_err));

  auto bin_min = [](const std::vector<std::uint64_t>& v, std::size_t bins) {
    std::vector<std::uint64_t> mins(bins, UINT64_MAX);
    for (std::size_t i = 0; i < v.size(); ++i) {
      mins[i % bins] = std::min(mins[i % bins], v[i]);
    }
    return mins;
  };
  const std::size_t nprobe = outcome.nprobe;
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
  ok &= demo::Check(
      exact && overlap * client::kApproxTopKBinsPerCluster >=
                   nprobe * (client::kApproxTopKBinsPerCluster - 1),
      "step 3: the %zu selected labels are exactly the top-k of the bin "
      "minima (%zu bins); %zu of the true %zu nearest lists selected "
      "(delta = 0.1 allows 10%% loss)\n",
      nprobe, outcome.num_bins, overlap, nprobe);
  const auto lists = s.snapshot.pack_lists();
  const std::size_t len = outcome.pir_element_size;
  const std::uint64_t pt = std::uint64_t{1} << common::pir::kPirPlainBits;
  std::uint64_t pir_max_err = 0;
  std::size_t pir_exact = 0;
  std::vector<std::uint32_t> padding(len);
  server::index::PackList(
      server::index::Cluster(std::vector<std::float32_t>(index.dims()), {}),
      index.corpus(), len / common::pir::PackedPointValues(index.dims()),
      padding);
  const auto& fetched = outcome.fetched->shares;
  const auto& fetched_labels = outcome.fetched->labels;
  std::size_t padded = 0;
  for (std::size_t b = 0; b < fetched.size(); ++b) {
    const bool is_padding = fetched_labels[b] == client::pir::kNoLabel;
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
  ok &= demo::Check(
      pir_max_err <= 1,
      "step 5: %zu buckets by batch PIR (%zu padding), client + server = "
      "the real list behind each label in %zu of %zu values, max error "
      "%llu (PIR2A's 1-bit error)\n",
      fetched.size(), padded, pir_exact, fetched.size() * len,
      static_cast<unsigned long long>(pir_max_err));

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
  ok &= demo::Check(
      same == kK && in_search * 10 >= kK * 9,
      "steps 6-8: the %zu revealed IDs are the plaintext %zu nearest of the "
      "%zu fetched points; %zu are in plaintext Search's top %zu\n",
      outcome.nearest.size(), kK, plain.size(), in_search, kK);
  return ok;
}

void Summary(const Outcome& outcome) {
  demo::Banner("Per-stage cost of one private query (this machine)");
  double total = 0;
  for (const Stage& s : outcome.stages) {
    total += s.seconds;
    if (s.sent_mb < 0) {
      std::printf("  %-36s %8.3f s\n", s.name, s.seconds);
    } else {
      std::printf("  %-36s %8.3f s   %7.2f MB up  %7.2f MB down\n", s.name,
                  s.seconds, s.sent_mb, s.received_mb);
    }
  }
  std::printf("  %-36s %8.3f s\n", "total", total);
  std::printf(
      "\n  %zu of %zu returned IDs equal plaintext IVF search (the "
      "private search ranks by 8-bit quantized distances, plaintext by float "
      "ones); private %.3f s/query vs plaintext %.4f s/query\n",
      outcome.agree, outcome.compared,
      outcome.private_seconds / static_cast<double>(kNumQueries),
      outcome.plain_seconds / static_cast<double>(kNumQueries));
}

}  // namespace

int main(int argc, char** argv) {
  const auto path = demo::ResolvePath(argc, argv);

  common::protocol::Channel channel;
  auto mpc_links = common::mpc::MakeInMemoryLinkPair();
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
  demo::Banner(
      "Verification (sees both parties' halves; not part of the protocol)");
  const bool verified = Verify(outcome, path);
  Summary(outcome);
  const bool agreed =
      outcome.compared > 0 && outcome.agree * 100 >= outcome.compared * 90;
  std::printf("\n%s\n", verified && agreed ? "RESULT: all checks passed"
                                           : "RESULT: CHECKS FAILED");
  return verified && agreed ? 0 : 1;
}
