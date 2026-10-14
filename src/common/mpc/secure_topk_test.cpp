#include "src/common/mpc/secure_topk.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/common/mpc/session.hpp"

namespace {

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

constexpr std::size_t kBits = 24;
constexpr std::uint32_t kMask = (1U << kBits) - 1;

// Runs `client` and `server` concurrently, each with its own Session over one
// end of a fresh in-memory link pair.
void RunTwoParty(const std::function<void(Session&)>& client,
                 const std::function<void(Session&)>& server) {
  static int pair_id = 0;
  auto links = MakeInMemoryLinkPair("test_" + std::to_string(pair_id++));
  std::thread server_thread([&] {
    Session s(links[kServerRank]);
    server(s);
  });
  Session c(links[kClientRank]);
  client(c);
  server_thread.join();
}

// Random additive sharing of `values` mod 2^kBits.
std::array<Vec, 2> Share(const Vec& values, std::mt19937_64& rng) {
  Vec c(values.size()), s(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    c[i] = static_cast<std::uint32_t>(rng()) & kMask;
    s[i] = (values[i] - c[i]) & kMask;
  }
  return {c, s};
}

struct Plain {
  Vec values;
  Vec ids;
};

// Runs SecureBinMin (or ApproxTopK if k > 0) on shared inputs and opens the
// result to the client.
Plain RunSecure(const Vec& values, const Vec& ids, std::size_t num_bins,
                std::size_t k = 0) {
  std::mt19937_64 rng(values.size() * 31 + num_bins);
  const auto v = Share(values, rng);
  const auto i = Share(ids, rng);
  Plain out;
  auto run = [&](Session& s, std::size_t rank) {
    const SharedPairs mine{v[rank], i[rank]};
    const SharedPairs res = k > 0 ? ApproxTopK(s, mine, k, num_bins)
                                  : SecureBinMin(s, mine, num_bins);
    Vec vals = RevealTo(s, res.values, kClientRank);
    Vec idxs = RevealTo(s, res.ids, kClientRank);
    if (rank == kClientRank) {
      out = {std::move(vals), std::move(idxs)};
    } else {
      CHECK(vals.empty() && idxs.empty());  // the server learns nothing
    }
  };
  RunTwoParty([&](Session& s) { run(s, kClientRank); },
              [&](Session& s) { run(s, kServerRank); });
  return out;
}

// Plaintext bin minimum with the same layout (item i -> bin i % num_bins).
Vec PlainBinMin(const Vec& values, std::size_t num_bins) {
  Vec mins(num_bins, UINT32_MAX);
  for (std::size_t i = 0; i < values.size(); ++i) {
    mins[i % num_bins] = std::min(mins[i % num_bins], values[i]);
  }
  return mins;
}

Vec RandomValues(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Vec v(n);
  for (auto& x : v) {
    x = static_cast<std::uint32_t>(rng() % ((1U << (kBits - 1)) - 1));
  }
  return v;
}

Vec Iota(std::size_t n) {
  Vec v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint32_t>(i);
  return v;
}

// Every bin's winner is that bin's minimum, and its id points at an item with
// that value in that bin.
void CheckBinMin(const Vec& values, std::size_t num_bins) {
  const Plain got = RunSecure(values, Iota(values.size()), num_bins);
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
  CheckBinMin(RandomValues(316, 1), 64);  // the centroid case: width 5
  CheckBinMin(RandomValues(10, 2), 3);    // uneven rows, padding
  CheckBinMin(RandomValues(7, 3), 7);     // one item per bin: no rounds
  CheckBinMin(RandomValues(1, 4), 1);
  CheckBinMin(RandomValues(1000, 5), 1);  // one bin: the global minimum
}

void TestBinMinTiesAndExtremes() {
  CheckBinMin(Vec(40, 1234), 8);  // all equal
  Vec v = RandomValues(50, 6);
  v[17] = 0;
  v[33] = (1U << (kBits - 1)) - 2;  // largest allowed value
  CheckBinMin(v, 5);
}

void TestApproxTopK() {
  const Vec values = RandomValues(316, 7);
  const Plain got = RunSecure(values, Iota(316), /*num_bins=*/64, /*k=*/32);
  CHECK(got.values.size() == 32);

  // Same as the plaintext two-stage computation: the 32 smallest of the 64
  // bin minima (ExactTopK), smallest first.
  Vec want = PlainBinMin(values, 64);
  std::ranges::sort(want);
  want.resize(32);
  std::set<std::uint32_t> ids;
  for (std::size_t i = 0; i < 32; ++i) {
    CHECK(got.values[i] == want[i]);
    CHECK(values[got.ids[i]] == got.values[i]);
    ids.insert(got.ids[i]);
  }
  CHECK(ids.size() == 32);  // 32 distinct items

  // The single-stage case (num_bins == k).
  const Plain one = RunSecure(values, Iota(316), 32, 32);
  CHECK(one.values == PlainBinMin(values, 32));
}

void TestRevealGoesToReceiverOnly() {
  const Vec secret = {5, 6, 7, kMask};
  std::mt19937_64 rng(8);
  const auto sh = Share(secret, rng);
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

void TestRejectsBadArguments() {
  RunTwoParty(
      [](Session& s) {
        const SharedPairs p{{1, 2, 3}, {0, 1, 2}};
        bool threw = false;
        try {
          (void)SecureBinMin(s, p, 4);
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        CHECK(threw);
        threw = false;
        try {
          (void)ApproxTopK(s, p, 3, 2);
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        CHECK(threw);
        threw = false;
        try {
          (void)SecureBinMin(s, SharedPairs{{1}, {}}, 1);
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        CHECK(threw);
      },
      [](Session&) {});
}

}  // namespace

int main() {
  TestBinMinShapes();
  TestBinMinTiesAndExtremes();
  TestApproxTopK();
  TestRevealGoesToReceiverOnly();
  TestRejectsBadArguments();
  std::puts("secure_topk_test: all checks passed");
  return 0;
}
