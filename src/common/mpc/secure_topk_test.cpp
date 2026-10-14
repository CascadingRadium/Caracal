#include "src/common/mpc/secure_topk.hpp"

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
#include <utility>
#include <vector>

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

constexpr std::size_t kBits = kDefaultShareBits;
constexpr std::uint32_t kMask = (1U << kBits) - 1;
// ApproxTopK's value contract: every value below 2^(bits-1) - 1.
constexpr std::uint32_t kBelow = (1U << (kBits - 1)) - 1;

// Runs `client` and `server` concurrently, each with its own Session over one
// end of a fresh in-memory link pair. Returns the bytes the server sent.
std::size_t RunTwoParty(const std::function<void(Session&)>& client,
                        const std::function<void(Session&)>& server) {
  static int pair_id = 0;
  auto links = MakeInMemoryLinkPair("secure_topk_" + std::to_string(pair_id++));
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

template <typename E, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const E&) {
    return true;
  }
  return false;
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

// Plaintext references: bin minima with the same layout (item i -> bin
// i % num_bins), and the k smallest values, ascending.
Vec PlainBinMin(const Vec& values, std::size_t num_bins) {
  Vec mins(num_bins, UINT32_MAX);
  for (std::size_t i = 0; i < values.size(); ++i) {
    mins[i % num_bins] = std::min(mins[i % num_bins], values[i]);
  }
  return mins;
}

Vec PlainTopK(Vec values, std::size_t k) {
  std::ranges::sort(values);
  values.resize(k);
  return values;
}

struct Result {
  Vec values;  // opened to the client
  Vec ids;
  std::array<SharedPairs, 2> shares;  // [rank], as the method returned them
  std::size_t server_bytes = 0;
};

using Method = std::function<SharedPairs(SecureTopK&, const SharedPairs&)>;

// Shares (values, ids), runs `method` on both sides, and opens the result to
// the client only.
Result RunSecure(const Vec& values, const Vec& ids, const Method& method,
                 std::size_t bits = kBits, std::uint64_t seed = 1) {
  std::mt19937_64 rng(seed * 7919 + values.size() * 31);
  const auto v = Share(values, bits, rng);
  const auto i = Share(ids, bits, rng);
  Result out;
  auto run = [&](Session& s, std::size_t rank) {
    SecureTopK topk(s, {.bits = bits});
    out.shares[rank] = method(topk, SharedPairs{v[rank], i[rank]});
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

Result RunApprox(const Vec& values, const Vec& ids, std::size_t k,
                 std::size_t num_bins) {
  return RunSecure(values, ids, [&](SecureTopK& topk, const SharedPairs& mine) {
    return topk.ApproxTopK(mine, k, num_bins);
  });
}

Result RunExact(const Vec& values, const Vec& ids, std::size_t k,
                std::size_t bits = kBits, std::uint64_t seed = 1) {
  return RunSecure(
      values, ids,
      [&](SecureTopK& topk, const SharedPairs& mine) {
        return topk.ExactTopK(mine, k);
      },
      bits, seed);
}

// ---- ApproxTopK

// With k == num_bins, ApproxTopK is stage 1 alone: every bin's winner is that
// bin's minimum, and its id points at an item with that value in that bin.
void CheckBinMin(const Vec& values, std::size_t num_bins) {
  const Result got = RunApprox(values, Iota(values.size()), num_bins, num_bins);
  const Vec want = PlainBinMin(values, num_bins);
  CHECK(got.values.size() == num_bins && got.ids.size() == num_bins);
  for (std::size_t b = 0; b < num_bins; ++b) {
    CHECK(got.values[b] == want[b]);
    CHECK(got.ids[b] < values.size());
    CHECK(got.ids[b] % num_bins == b);
    CHECK(values[got.ids[b]] == want[b]);
  }
}

void TestBinMinShapes() {
  CheckBinMin(RandomValues(316, kBelow, 1), 64);  // width 5
  CheckBinMin(RandomValues(10, kBelow, 2), 3);    // uneven rows, padding
  CheckBinMin(RandomValues(7, kBelow, 3), 7);     // one item per bin: no rounds
  CheckBinMin(RandomValues(1, kBelow, 4), 1);
  CheckBinMin(RandomValues(1000, kBelow, 5), 1);  // one bin: the minimum
}

void TestBinMinTiesAndExtremes() {
  CheckBinMin(Vec(40, 1234), 8);  // all equal
  Vec v = RandomValues(50, kBelow, 6);
  v[17] = 0;
  v[33] = kBelow - 1;  // largest allowed value
  CheckBinMin(v, 5);
}

// Two stages: the 32 smallest of the 64 bin minima, smallest first.
void TestApproxTopK() {
  const Vec values = RandomValues(316, kBelow, 7);
  const Result got = RunApprox(values, Iota(316), 32, 64);
  CHECK(got.values == PlainTopK(PlainBinMin(values, 64), 32));
  std::set<std::uint32_t> ids;
  for (std::size_t i = 0; i < 32; ++i) {
    CHECK(values[got.ids[i]] == got.values[i]);
    ids.insert(got.ids[i]);
  }
  CHECK(ids.size() == 32);  // 32 distinct items
}

// With one bin per item, stage 1 is free and the result is exact.
void TestApproxTopKWithOneBinPerItemIsExact() {
  const Vec values = RandomValues(120, kBelow, 60);
  CHECK(RunApprox(values, Iota(120), 10, 120).values == PlainTopK(values, 10));
}

// ---- ExactTopK

// The opened values are exactly the k smallest, ascending, and the ids are k
// distinct input ids, each carrying its own value.
void CheckExactTopK(const Vec& values, const Vec& ids, std::size_t k,
                    std::size_t bits = kBits) {
  const Result got = RunExact(values, ids, k, bits);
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

void TestExactShapes() {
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
    CheckExactTopK(RandomValues(n, kBelow, seed), Iota(n), k);
    ++seed;
  }
}

void TestExactTiesAndExtremes() {
  CheckExactTopK(Vec(40, 1234), Iota(40), 8);            // all equal
  CheckExactTopK(RandomValues(50, 3, 20), Iota(50), 9);  // few distinct values
  Vec v = RandomValues(30, 1000, 21);
  v[4] = 0;
  v[11] = kMask - 1;  // the largest value ExactTopK allows at 24 bits
  CheckExactTopK(v, Iota(30), 30);  // everything, so both extremes come out
  CheckExactTopK(v, Iota(30), 1);   // the minimum
}

// Ids need not be 0..n-1, and need not be small.
void TestExactArbitraryIds() {
  const Vec values = RandomValues(60, 1U << 20, 30);
  std::mt19937_64 rng(31);
  std::set<std::uint32_t> unique;
  while (unique.size() < 60) {
    unique.insert(static_cast<std::uint32_t>(rng() & kMask));
  }
  Vec ids(unique.begin(), unique.end());
  std::ranges::shuffle(ids, rng);
  CheckExactTopK(values, ids, 12);
}

void TestExactOtherWidths() {
  CheckExactTopK(RandomValues(45, 255, 40), Iota(45), 6, /*bits=*/8);
  CheckExactTopK(RandomValues(45, (1U << 31) - 1, 41), Iota(45), 6,
                 /*bits=*/31);
}

// Each call draws fresh masks: the same inputs give different shares, the
// same opened result.
void TestExactFreshMasks() {
  const Vec values = RandomValues(20, 1000, 50);
  const Result a = RunExact(values, Iota(20), 4, kBits, /*seed=*/1);
  const Result b = RunExact(values, Iota(20), 4, kBits, /*seed=*/1);
  CHECK(a.values == b.values);
  CHECK(a.shares[kServerRank].values != b.shares[kServerRank].values);
  CHECK(a.shares[kClientRank].values != b.shares[kClientRank].values);
}

// Both parties notice when they disagree on the shape, and stop.
void TestExactMismatchedCallsFail() {
  bool client_threw = false;
  bool server_threw = false;
  RunTwoParty(
      [&](Session& s) {
        client_threw = Throws<std::runtime_error>([&] {
          (void)SecureTopK(s).ExactTopK(SharedPairs{Vec(10, 0), Iota(10)}, 2);
        });
      },
      [&](Session& s) {
        server_threw = Throws<std::runtime_error>([&] {
          (void)SecureTopK(s).ExactTopK(SharedPairs{Vec(10, 0), Iota(10)}, 3);
        });
      });
  CHECK(client_threw && server_threw);
}

// The demo's selection size (100K vectors: 3,334 lists, nprobe 18): exact,
// and how long it takes and what it sends.
void TestExactDemoSize() {
  const Vec values = RandomValues(3334, kBelow, 70);
  const auto start = std::chrono::steady_clock::now();
  const Result got = RunExact(values, Iota(3334), 18);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  CHECK(got.values == PlainTopK(values, 18));
  std::printf("ExactTopK n=3334 k=18 bits=24: %.2f s, server sent %.1f MB\n",
              seconds, static_cast<double>(got.server_bytes) / 1e6);
}

// ---- RevealTo and argument checks

void TestRevealGoesToReceiverOnly() {
  const Vec secret = {5, 6, 7, kMask};
  std::mt19937_64 rng(8);
  const auto sh = Share(secret, kBits, rng);
  Vec at_client, at_server;
  RunTwoParty(
      [&](Session& s) {
        at_client = RevealTo(s, sh[kClientRank], kClientRank);
      },
      [&](Session& s) {
        at_server = RevealTo(s, sh[kServerRank], kClientRank);
      });
  CHECK(at_client == secret);
  CHECK(at_server.empty());
}

// Local mistakes are caught before any message, so a lone party can test them.
void TestRejectsBadArguments() {
  RunTwoParty(
      [](Session& s) {
        SecureTopK topk(s);
        const SharedPairs three{{1, 2, 3}, {0, 1, 2}};
        const SharedPairs uneven{{1, 2}, {0}};
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ApproxTopK(three, 3, 2); }));  // bins < k
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ApproxTopK(three, 1, 4); }));  // bins > n
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ApproxTopK(three, 0, 1); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ApproxTopK(uneven, 1, 1); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ExactTopK(three, 0); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ExactTopK(three, 4); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ExactTopK(uneven, 1); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { (void)topk.ExactTopK(SharedPairs{}, 1); }));
        CHECK(
            Throws<std::invalid_argument>([&] { SecureTopK(s, {.bits = 1}); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { SecureTopK(s, {.bits = 32}); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { SecureTopK(s, {.compare_radix = 0}); }));
        CHECK(Throws<std::invalid_argument>(
            [&] { SecureTopK(s, {.compare_radix = 5}); }));
      },
      [](Session&) {});
}

}  // namespace

int main() {
  TestBinMinShapes();
  TestBinMinTiesAndExtremes();
  TestApproxTopK();
  TestApproxTopKWithOneBinPerItemIsExact();
  TestExactShapes();
  TestExactTiesAndExtremes();
  TestExactArbitraryIds();
  TestExactOtherWidths();
  TestExactFreshMasks();
  TestExactMismatchedCallsFail();
  TestExactDemoSize();
  TestRevealGoesToReceiverOnly();
  TestRejectsBadArguments();
  std::puts("secure_topk_test: all checks passed");
  return 0;
}
