#include "src/common/mpc/point_distances.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/common/mpc/secure_topk.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/testing/check.hpp"
#include "src/testing/links.hpp"
#include "yacl/link/context.h"

namespace {

using caracal::testing::Throws;

using namespace caracal::common::mpc;
using caracal::common::pir::kIdBytes;
using caracal::common::pir::kMaxDims;
using caracal::common::pir::kNormBytes;
using caracal::common::pir::kPaddingId;
using caracal::common::pir::PackedPointValues;
using caracal::common::pir::PadValue;
using Vec = std::vector<std::uint32_t>;

constexpr std::uint32_t kPirMask = (1U << 12) - 1;
constexpr std::uint32_t kMask = (1U << kDefaultShareBits) - 1;

void RunTwoParty(const std::function<void(Session&)>& client,
                 const std::function<void(Session&)>& server) {
  static int pair_id = 0;
  auto links = caracal::testing::InMemoryLinkPair("point_distances_" +
                                                  std::to_string(pair_id++));
  std::thread server_thread([&] {
    Session s(links[kServerRank]);
    server(s);
  });
  {
    Session c(links[kClientRank]);
    client(c);
  }
  server_thread.join();
}

struct Point {
  Vec coords;
  std::uint32_t id = 0;
};

void PutBytes(std::uint32_t value, std::size_t count, std::size_t at,
              Vec& out) {
  for (std::size_t b = 0; b < count; ++b) {
    out[at + b] = PadValue((value >> (8 * (count - 1 - b))) & 0xFF);
  }
}

std::uint32_t SquaredNorm(const Vec& v) {
  std::uint32_t s = 0;
  for (const std::uint32_t x : v) {
    s += x * x;
  }
  return s;
}

std::uint32_t Distance(const Vec& a, const Vec& b) {
  std::uint32_t s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const auto d = static_cast<std::int64_t>(a[i]) - b[i];
    s += static_cast<std::uint32_t>(d * d);
  }
  return s;
}

struct Outcome {
  std::array<SharedPairs, 2> shares;
  std::size_t bytes = 0;
  std::vector<double> seconds;
};

Outcome Run(const std::vector<Point>& points, const Vec& query,
            std::size_t padding, std::uint64_t seed, std::size_t runs = 1) {
  const std::size_t d = query.size();
  const std::size_t width = PackedPointValues(d);
  const std::size_t total = points.size() + padding;
  Vec packed(total * width);
  for (std::size_t p = 0; p < total; ++p) {
    const std::size_t at = p * width;
    if (p < points.size()) {
      for (std::size_t i = 0; i < d; ++i) {
        packed[at + i] = PadValue(points[p].coords[i]);
      }
      PutBytes(points[p].id, kIdBytes, at + d, packed);
      PutBytes(SquaredNorm(points[p].coords), kNormBytes, at + d + kIdBytes,
               packed);
    } else {
      for (std::size_t i = 0; i < d; ++i) {
        packed[at + i] = PadValue(0);
      }
      PutBytes(kPaddingId, kIdBytes, at + d, packed);
      PutBytes(static_cast<std::uint32_t>(255 * 255 * d), kNormBytes,
               at + d + kIdBytes, packed);
    }
  }

  std::mt19937_64 rng(seed);
  Vec client_pir(packed.size()), server_pir(packed.size());
  for (std::size_t j = 0; j < packed.size(); ++j) {
    const std::uint32_t err = static_cast<std::uint32_t>(rng() % 3) - 1;
    server_pir[j] = static_cast<std::uint32_t>(rng()) & kPirMask;
    client_pir[j] = (packed[j] + err - server_pir[j]) & kPirMask;
  }

  const ServerPointShares prepared =
      PointDistances::PrepareServer(server_pir, d);
  EXPECT(prepared.coordinate_rows.size() == total * d);
  Vec client_ip(total), server_ip(total);
  for (std::size_t p = 0; p < total; ++p) {
    std::uint32_t ip = 0;
    for (std::size_t i = 0; i < d; ++i) {
      EXPECT(prepared.coordinate_rows[p * d + i] < 512);
      ip += query[i] * prepared.coordinate_rows[p * d + i];
    }
    const std::uint32_t err = static_cast<std::uint32_t>(rng() % 3) - 1;
    server_ip[p] = static_cast<std::uint32_t>(rng()) & kMask;
    client_ip[p] = (ip + err - server_ip[p]) & kMask;
  }

  Outcome out;
  std::array<std::size_t, 2> before{};
  std::array<std::size_t, 2> after{};
  (void)RunTwoParty(
      [&](Session& s) {
        for (std::size_t r = 0; r < runs; ++r) {
          before[kClientRank] = s.link().GetStats()->sent_bytes;
          const auto start = std::chrono::steady_clock::now();
          out.shares[kClientRank] =
              PointDistances(s, d).Client(client_pir, query, client_ip);
          out.seconds.push_back(std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count());
          after[kClientRank] = s.link().GetStats()->sent_bytes;
        }
      },
      [&](Session& s) {
        for (std::size_t r = 0; r < runs; ++r) {
          before[kServerRank] = s.link().GetStats()->sent_bytes;
          out.shares[kServerRank] =
              PointDistances(s, d).Server(prepared, server_ip);
          after[kServerRank] = s.link().GetStats()->sent_bytes;
        }
      });
  out.bytes = after[0] - before[0] + after[1] - before[1];
  return out;
}

Vec Open(const std::array<SharedPairs, 2>& s, bool ids) {
  const Vec& c = ids ? s[0].ids : s[0].values;
  const Vec& v = ids ? s[1].ids : s[1].values;
  Vec out(c.size());
  for (std::size_t i = 0; i < c.size(); ++i) {
    out[i] = (c[i] + v[i]) & kMask;
  }
  return out;
}

void CheckOutcome(const std::vector<Point>& points, const Vec& query,
                  std::size_t padding, std::uint64_t seed) {
  const Outcome got = Run(points, query, padding, seed);
  const Vec dist = Open(got.shares, false);
  const Vec ids = Open(got.shares, true);
  EXPECT(dist.size() == points.size() + padding);
  for (std::size_t p = 0; p < points.size(); ++p) {
    const std::uint32_t want =
        Distance(points[p].coords, query) + kDistanceOffset;
    EXPECT(ids[p] == points[p].id);
    EXPECT(dist[p] + 2 >= want && dist[p] <= want + 2);
  }
  const std::uint32_t pad_want =
      SquaredNorm(query) +
      static_cast<std::uint32_t>(255 * 255 * query.size()) + kDistanceOffset;
  for (std::size_t p = points.size(); p < dist.size(); ++p) {
    EXPECT(ids[p] == kPaddingId);
    EXPECT(dist[p] + 2 >= pad_want && dist[p] <= pad_want + 2);
  }
}

std::vector<Point> RandomPoints(std::size_t n, std::size_t d,
                                std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<Point> points(n);
  for (Point& p : points) {
    p.coords.resize(d);
    for (auto& c : p.coords) {
      c = static_cast<std::uint32_t>(rng() % 256);
    }
    p.id = static_cast<std::uint32_t>(rng() % kPaddingId);
  }
  return points;
}

Vec RandomQuery(std::size_t d, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Vec q(d);
  for (auto& c : q) {
    c = static_cast<std::uint32_t>(rng() % 256);
  }
  return q;
}

void TestRandomPoints() {
  CheckOutcome(RandomPoints(300, 16, 1), RandomQuery(16, 2), 20, 3);
  CheckOutcome(RandomPoints(40, 128, 4), RandomQuery(128, 5), 3, 6);
}

void TestExtremes() {
  const std::size_t d = kMaxDims;
  const Vec zeros(d, 0), full(d, 255);
  const std::vector<Point> points = {
      {zeros, 0}, {full, kPaddingId - 1}, {full, 12345}, {zeros, 1}};
  CheckOutcome(points, full, 2, 7);
  CheckOutcome(points, zeros, 2, 8);
  const Outcome exact = Run(points, full, 0, 9);
  const Vec dist = Open(exact.shares, false);
  EXPECT(dist[1] <= kDistanceOffset + 2);
}

void TestSiftSize() {
  const std::vector<Point> points = RandomPoints(32 * 30, 128, 10);
  const Outcome got = Run(points, RandomQuery(128, 11), 0, 12, 2);
  std::printf(
      "PointDistances 960 points d=128: first run %.2f s (OT setup), then "
      "%.2f s and %.2f MB\n",
      got.seconds[0], got.seconds[1], static_cast<double>(got.bytes) / 1e6);
}

void TestArgumentChecks() {
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)PointDistances::PrepareServer(Vec(10, 0), 16); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { (void)PointDistances::PrepareServer(Vec{}, 16); }));
}

}  // namespace

int main() {
  TestRandomPoints();
  TestExtremes();
  TestSiftSize();
  TestArgumentChecks();
  std::puts("point_distances_test: all checks passed");
  return 0;
}
