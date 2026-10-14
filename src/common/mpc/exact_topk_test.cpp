#include "src/common/mpc/exact_topk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/common/mpc/secure_topk.hpp"
#include "src/common/mpc/session.hpp"
#include "yacl/link/context.h"

namespace {

#undef CHECK  // yacl's headers bring their own
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using namespace caracal::common::mpc;
using Vec = std::vector<std::uint32_t>;

// Runs `client` and `server` concurrently, each with its own Session over one
// end of a fresh in-memory link pair. Returns the bytes the server sent.
std::size_t RunTwoParty(const std::function<void(Session&)>& client,
                        const std::function<void(Session&)>& server) {
  static int pair_id = 0;
  auto links = MakeInMemoryLinkPair("exact_topk_" + std::to_string(pair_id++));
  std::thread server_thread([&] {
    Session s(links[kServerRank]);
    server(s);
  });
  {
    Session c(links[kClientRank]);
    client(c);
  }
  server_thread.join();
  return links[kServerRank]->GetStats()->sent_bytes;
}

// Random additive sharing mod 2^bits.
std::array<Vec, 2> Share(const Vec& plain, std::size_t bits,
                         std::mt19937_64& rng) {
  const std::uint32_t mask = (std::uint32_t{1} << bits) - 1;
  Vec c(plain.size()), s(plain.size());
  for (std::size_t i = 0; i < plain.size(); ++i) {
    c[i] = static_cast<std::uint32_t>(rng()) & mask;
    s[i] = (plain[i] - c[i]) & mask;
  }
  return {c, s};
}

struct Result {
  Vec values;  // opened to the client
  Vec ids;
  std::array<SharedPairs, 2> shares;  // [rank], as Select returned them
  std::size_t server_bytes = 0;
};

// Shares (values, ids), runs ExactTopK on both sides, and opens the result to
// the client only.
Result RunSecure(const Vec& values, const Vec& ids, std::size_t k,
                 std::size_t bits = 24, std::uint64_t seed = 1) {
  std::mt19937_64 rng(seed * 7919 + values.size() * 31 + k);
  const auto v = Share(values, bits, rng);
  const auto i = Share(ids, bits, rng);
  Result out;
  auto run = [&](Session& s, std::size_t rank) {
    out.shares[rank] =
        ExactTopK(s, bits).Select(SharedPairs{v[rank], i[rank]}, k);
    Vec vals = RevealTo(s, out.shares[rank].values, kClientRank, bits);
    Vec idxs = RevealTo(s, out.shares[rank].ids, kClientRank, bits);
    if (rank == kClientRank) {
      out.values = std::move(vals);
      out.ids = std::move(idxs);
    } else {
      CHECK(vals.empty() && idxs.empty());  // the server learns nothing
    }
  };
  out.server_bytes = RunTwoParty([&](Session& s) { run(s, kClientRank); },
                                 [&](Session& s) { run(s, kServerRank); });
  return out;
}

// Plaintext reference: the k smallest values, ascending.
Vec PlainTopK(Vec values, std::size_t k) {
  std::ranges::sort(values);
  values.resize(k);
  return values;
}

Vec RandomValues(std::size_t n, std::uint32_t below, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Vec v(n);
  for (auto& x : v) {
    x = static_cast<std::uint32_t>(rng() % below);
  }
  return v;
}

Vec Iota(std::size_t n) {
  Vec v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] = static_cast<std::uint32_t>(i);
  }
  return v;
}

// The opened values are exactly the k smallest, ascending, and the ids are
// k distinct input ids, each carrying its own value.
void CheckTopK(const Vec& values, const Vec& ids, std::size_t k,
               std::size_t bits = 24, std::uint64_t seed = 1) {
  const Result got = RunSecure(values, ids, k, bits, seed);
  CHECK(got.values == PlainTopK(values, k));
  CHECK(got.ids.size() == k);
  std::set<std::size_t> picked;
  for (std::size_t t = 0; t < k; ++t) {
    const auto at = std::ranges::find(ids, got.ids[t]);
    CHECK(at != ids.end());
    const auto pos = static_cast<std::size_t>(at - ids.begin());
    CHECK(values[pos] == got.values[t]);
    picked.insert(pos);
  }
  CHECK(picked.size() == k);
}

void TestShapes() {
  const std::uint32_t below = (1U << 23) - 1;  // ApproxTopK's value contract
  std::uint64_t seed = 10;
  for (const auto& [n, k] : std::vector<std::pair<std::size_t, std::size_t>>{
           {1, 1},
           {2, 1},
           {5, 1},  // a plain minimum
           {3, 3},  // k = n: a full sort
           {7, 7},
           {10, 3},  // padded to 12
           {17, 4},  // padded, odd block count
           {40, 8},  // power-of-two k, 5 blocks
           {64, 13},
           {100, 18},  // the default nprobe at 100K vectors
           {316, 32}}) {
    CheckTopK(RandomValues(n, below, seed), Iota(n), k);
    ++seed;
  }
}

void TestTiesAndExtremes() {
  CheckTopK(Vec(40, 1234), Iota(40), 8);            // all equal
  CheckTopK(RandomValues(50, 3, 20), Iota(50), 9);  // few distinct values
  Vec v = RandomValues(30, 1000, 21);
  v[4] = 0;
  v[11] = (1U << 24) - 2;      // the largest value ExactTopK allows at 24 bits
  CheckTopK(v, Iota(30), 30);  // everything, so both extremes come out
  CheckTopK(v, Iota(30), 1);   // the minimum
}

// Ids need not be 0..n-1, and need not be small.
void TestArbitraryIds() {
  const Vec values = RandomValues(60, 1U << 20, 30);
  std::mt19937_64 rng(31);
  std::set<std::uint32_t> unique;
  while (unique.size() < 60) {
    unique.insert(static_cast<std::uint32_t>(rng() & ((1U << 24) - 1)));
  }
  Vec ids(unique.begin(), unique.end());
  std::ranges::shuffle(ids, rng);
  CheckTopK(values, ids, 12);
}

void TestOtherWidths() {
  CheckTopK(RandomValues(45, 255, 40), Iota(45), 6, /*bits=*/8);
  CheckTopK(RandomValues(45, (1U << 31) - 1, 41), Iota(45), 6, /*bits=*/31);
}

// Each call draws fresh masks: the same inputs give different shares, the
// same opened result.
void TestFreshMasks() {
  const Vec values = RandomValues(20, 1000, 50);
  const Result a = RunSecure(values, Iota(20), 4, 24, /*seed=*/1);
  const Result b = RunSecure(values, Iota(20), 4, 24, /*seed=*/1);
  CHECK(a.values == b.values);
  CHECK(a.shares[kServerRank].values != b.shares[kServerRank].values);
  CHECK(a.shares[kClientRank].values != b.shares[kClientRank].values);
}

template <typename E, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const E&) {
    return true;
  }
  return false;
}

// Local mistakes are caught before any message, so a lone party can test them.
void TestRejectsBadArguments() {
  RunTwoParty(
      [](Session& s) {
        ExactTopK topk(s);
        const SharedPairs three{{1, 2, 3}, {0, 1, 2}};
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.Select(three, 0); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.Select(three, 4); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.Select(SharedPairs{{1, 2}, {0}}, 1); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.Select(SharedPairs{}, 1); }));
        CHECK(Throws<std::invalid_argument>([&] { ExactTopK(s, 1); }));
        CHECK(Throws<std::invalid_argument>([&] { ExactTopK(s, 32); }));
      },
      [](Session&) {});
}

// Both parties notice when they disagree on the shape, and stop.
void TestMismatchedCallsFail() {
  bool client_threw = false;
  bool server_threw = false;
  RunTwoParty(
      [&](Session& s) {
        client_threw = Throws<std::runtime_error>([&] {
          (void)ExactTopK(s).Select(SharedPairs{Vec(10, 0), Iota(10)}, 2);
        });
      },
      [&](Session& s) {
        server_threw = Throws<std::runtime_error>([&] {
          (void)ExactTopK(s).Select(SharedPairs{Vec(10, 0), Iota(10)}, 3);
        });
      });
  CHECK(client_threw && server_threw);
}

// ApproxTopK's second stage is ExactTopK: with one bin per item it is exact.
void TestApproxTopKWithOneBinPerItemIsExact() {
  const Vec values = RandomValues(120, (1U << 23) - 1, 60);
  std::mt19937_64 rng(61);
  const auto v = Share(values, 24, rng);
  const auto i = Share(Iota(120), 24, rng);
  Vec opened;
  auto run = [&](Session& s, std::size_t rank) {
    const SharedPairs res = ApproxTopK(s, SharedPairs{v[rank], i[rank]},
                                       /*k=*/10, /*num_bins=*/120);
    Vec vals = RevealTo(s, res.values, kClientRank);
    if (rank == kClientRank) {
      opened = std::move(vals);
    }
  };
  RunTwoParty([&](Session& s) { run(s, kClientRank); },
              [&](Session& s) { run(s, kServerRank); });
  CHECK(opened == PlainTopK(values, 10));
}

// The demo's selection size (100K vectors: 3,334 lists, nprobe 18): exact,
// and how long it takes and what it sends.
void TestDemoSize() {
  const Vec values = RandomValues(3334, (1U << 23) - 1, 70);
  const auto start = std::chrono::steady_clock::now();
  const Result got = RunSecure(values, Iota(3334), 18);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  CHECK(got.values == PlainTopK(values, 18));
  std::printf("ExactTopK n=3334 k=18 bits=24: %.2f s, server sent %.1f MB\n",
              seconds, static_cast<double>(got.server_bytes) / 1e6);
}

}  // namespace

int main() {
  TestShapes();
  TestTiesAndExtremes();
  TestArbitraryIds();
  TestOtherWidths();
  TestFreshMasks();
  TestRejectsBadArguments();
  TestMismatchedCallsFail();
  TestApproxTopKWithOneBinPerItemIsExact();
  TestDemoSize();
  std::puts("exact_topk_test: all checks passed");
  return 0;
}
