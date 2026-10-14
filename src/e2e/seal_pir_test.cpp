#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "seal/seal.h"
#include "src/client/he_client.hpp"
#include "src/client/pir_client.hpp"
#include "src/common/he/bfv.hpp"
#include "src/server/he_server.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/pir_server.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using namespace caracal::client;
using namespace caracal::common::pir;
using namespace caracal::server;
using caracal::client::HeClient;
using caracal::common::he::BfvParams;
using caracal::server::HeServer;
using caracal::server::index::PirDatabase;

constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// Distance mod t between two residues: min(|a - b|, t - |a - b|).
std::uint64_t ModDistance(std::uint64_t a, std::uint64_t b, std::uint64_t t) {
  const std::uint64_t d = (a + t - b) % t;
  return std::min(d, t - d);
}

// Both parties' HE blocks for one session, plus the PIR client and server
// over them (the server holds the client's public and Galois keys only).
struct Session {
  explicit Session(PirParams params)
      : he_params(PirHeParams()),
        client_he0(he_params[0]),
        client_he1(he_params[1]),
        server_he0(he_params[0], client_he0.public_key_bytes()),
        server_he1(he_params[1], client_he1.public_key_bytes()),
        client(params, client_he0, client_he1),
        galois(client.GaloisKeysBytes()),
        server(params, server_he0, server_he1, galois[0], galois[1]) {}

  std::array<BfvParams, 2> he_params;
  HeClient client_he0;
  HeClient client_he1;
  HeServer server_he0;
  HeServer server_he1;
  PirClient client;
  std::array<std::vector<std::uint8_t>, 2> galois;
  PirServer server;
};

std::vector<std::uint32_t> RandomElements(const PirParams& params,
                                          std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::uint32_t> out(params.num_elements * params.element_coeffs);
  for (auto& v : out) v = static_cast<std::uint32_t>(rng() % kT);
  return out;
}

std::vector<std::uint32_t> RandomOrder(std::size_t n, std::uint64_t seed) {
  std::vector<std::uint32_t> order(n);
  std::iota(order.begin(), order.end(), 0U);
  std::mt19937_64 rng(seed);
  std::ranges::shuffle(order, rng);
  return order;
}

void TestParams() {
  const auto he = PirHeParams();
  CHECK(he[0].poly_degree == 4096 && he[1].poly_degree == 4096);
  CHECK(caracal::common::he::PlainModulus(he[0]) == kT);
  // Layer 1's t is layer 0's first (24-bit) prime.
  const std::uint64_t p = caracal::common::he::PlainModulus(he[1]);
  CHECK(p > (1U << 23) && p < (1U << 24));
  const seal::SEALContext c0 = caracal::common::he::MakeBfvContext(he[0]);
  CHECK(c0.last_context_data()->parms().coeff_modulus().front().value() == p);

  CHECK((GridShape({.num_elements = 316, .element_coeffs = 1}) ==
         std::array<std::size_t, 2>{18, 18}));
  CHECK((GridShape({.num_elements = 37, .element_coeffs = 1}) ==
         std::array<std::size_t, 2>{7, 6}));
  CHECK((GridShape({.num_elements = 1, .element_coeffs = 1}) ==
         std::array<std::size_t, 2>{2, 2}));
  CHECK(NumSlices({.num_elements = 1, .element_coeffs = 4096}) == 1);
  CHECK(NumSlices({.num_elements = 1, .element_coeffs = 4097}) == 2);
}

// DecodeSelector gives back the original one-hot selector: decrypted, every
// ciphertext is 0 except a single 1 at the requested row (resp. column), in
// the constant term.
void TestDecodeSelectorGivesOneHot() {
  const PirParams params{.num_elements = 37, .element_coeffs = 10};
  Session s(params);
  const auto grid = GridShape(params);
  for (const std::size_t index : {0UL, 5UL, 17UL, 36UL}) {
    const ExpandedSelector expanded =
        s.server.DecodeSelector(s.client.EncodeSelector(index));
    const std::array<std::size_t, 2> want = {index / grid[1], index % grid[1]};
    std::array<HeClient*, 2> he = {&s.client_he0, &s.client_he1};
    for (std::size_t layer = 0; layer < 2; ++layer) {
      CHECK(expanded.layers[layer].size() == grid[layer]);
      for (std::size_t j = 0; j < grid[layer]; ++j) {
        const auto coeffs = he[layer]->Decrypt(expanded.layers[layer][j]);
        CHECK(coeffs[0] == (j == want[layer] ? 1U : 0U));
        CHECK(std::all_of(coeffs.begin() + 1, coeffs.end(),
                          [](std::uint64_t c) { return c == 0; }));
      }
    }
  }
}

// The full path under a shuffle: shares reconstruct element order[index]
// within +-1 per value, and the client's share alone is masked.
void TestRespondReconstructsUnderShuffle() {
  const PirParams params{.num_elements = 37,
                         .element_coeffs = 5000};  // 2 slices
  Session s(params);
  const auto elements = RandomElements(params, 11);
  const PirDatabase db(params, elements);
  const auto order = RandomOrder(params.num_elements, 12);
  const std::size_t len = params.element_coeffs;

  std::size_t total = 0;
  std::size_t exact = 0;
  for (const std::size_t index : {0UL, 1UL, 20UL, 36UL}) {
    const Answer answer = s.server.Respond(
        s.server.DecodeSelector(s.client.EncodeSelector(index)), db, order);
    CHECK(answer.for_client.ciphertexts.size() == 2 * NumSlices(params));
    CHECK(answer.server_shares.size() == len);
    const auto client_share = s.client.DecodeReply(answer.for_client);
    CHECK(client_share.size() == len);

    std::size_t unmasked = 0;
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t want = elements[order[index] * len + i];
      const std::uint64_t sum =
          (client_share[i] + answer.server_shares[i]) % kT;
      CHECK(ModDistance(sum, want, kT) <= 1);
      exact += (sum == want);
      unmasked += (client_share[i] == want);
      ++total;
    }
    CHECK(unmasked < len / 100);  // P(share == value) is about 2^-12
  }
  std::printf("PIR2A: %zu of %zu values exact, the rest off by 1\n", exact,
              total);
  CHECK(exact > total * 9 / 10);  // the +-1 error is the exception
}

// Tiny databases: grids with empty cells, all-zero elements.
void TestSmallAndZeroDatabases() {
  for (const std::size_t num : {1UL, 4UL}) {
    const PirParams params{.num_elements = num, .element_coeffs = 3};
    Session s(params);
    std::vector<std::uint32_t> elements(num * 3, 0);
    if (num > 1) elements[3] = 7;  // element 1 = {7, 0, 0}
    const PirDatabase db(params, elements);
    const auto order = RandomOrder(num, 13);
    for (std::size_t index = 0; index < num; ++index) {
      const Answer answer = s.server.Respond(
          s.server.DecodeSelector(s.client.EncodeSelector(index)), db, order);
      const auto share = s.client.DecodeReply(answer.for_client);
      for (std::size_t i = 0; i < 3; ++i) {
        const std::uint64_t sum = (share[i] + answer.server_shares[i]) % kT;
        CHECK(ModDistance(sum, elements[order[index] * 3 + i], kT) <= 1);
      }
    }
  }
}

// Through bytes, as over the network: same result as passing objects.
void TestBytesRoundTrip() {
  const PirParams params{.num_elements = 10, .element_coeffs = 50};
  Session s(params);
  const auto elements = RandomElements(params, 14);
  const PirDatabase db(params, elements);
  const auto order = RandomOrder(params.num_elements, 15);

  const auto selector_bytes = s.client.EncodeSelector(6).ToBytes();
  CHECK(selector_bytes.size() == 2);
  const Answer answer = s.server.Respond(
      s.server.DecodeSelector(s.server.LoadSelector(selector_bytes)), db,
      order);
  const auto direct = s.client.DecodeReply(answer.for_client);
  const auto loaded =
      s.client.DecodeReply(s.client.LoadReply(answer.for_client.ToBytes()));
  CHECK(direct == loaded);
  for (std::size_t i = 0; i < params.element_coeffs; ++i) {
    const std::uint64_t sum = (loaded[i] + answer.server_shares[i]) % kT;
    CHECK(ModDistance(sum, elements[order[6] * 50 + i], kT) <= 1);
  }
}

// A database viewing encoded words, as the index file stores them, answers
// like the database that owns them.
void TestViewMatchesOwner() {
  const PirParams params{.num_elements = 10, .element_coeffs = 50};
  Session s(params);
  const auto elements = RandomElements(params, 19);
  const PirDatabase owner(params, elements);
  const PirDatabase view(params, owner.words());
  CHECK(view.words().data() == owner.words().data());
  const auto order = RandomOrder(params.num_elements, 20);

  const Answer answer = s.server.Respond(
      s.server.DecodeSelector(s.client.EncodeSelector(3)), view, order);
  const auto share = s.client.DecodeReply(answer.for_client);
  for (std::size_t i = 0; i < params.element_coeffs; ++i) {
    const std::uint64_t sum = (share[i] + answer.server_shares[i]) % kT;
    CHECK(ModDistance(sum, elements[order[3] * 50 + i], kT) <= 1);
  }

  // A view of the wrong length.
  CHECK(Throws<std::invalid_argument>([&] {
    PirDatabase bad(params, owner.words().first(owner.words().size() - 1));
  }));
}

// A grid smaller than the database, as for a batch-PIR bucket: its cells
// hold database elements, the padding element, or nothing.
void TestRespondOverCells() {
  const PirParams db_params{.num_elements = 10, .element_coeffs = 40};
  const auto elements = RandomElements(db_params, 21);
  const PirDatabase db(db_params, elements);
  const PirParams one{.num_elements = 1, .element_coeffs = 40};
  const auto padding_values = RandomElements(one, 22);
  const PirDatabase padding(one, padding_values);
  const PirParams grid{.num_elements = 6, .element_coeffs = 40};
  Session s(grid);
  const std::vector<std::uint32_t> cells = {7, 2,          kPaddingCell,
                                            9, kEmptyCell, kEmptyCell};

  for (std::size_t index = 0; index < cells.size(); ++index) {
    const Answer answer = s.server.Respond(
        s.server.DecodeSelector(s.client.EncodeSelector(index)), db, cells,
        &padding);
    const auto share = s.client.DecodeReply(answer.for_client);
    for (std::size_t i = 0; i < 40; ++i) {
      const std::uint64_t want = cells[index] == kEmptyCell ? 0
                                 : cells[index] == kPaddingCell
                                     ? padding_values[i]
                                     : elements[cells[index] * 40 + i];
      const std::uint64_t sum = (share[i] + answer.server_shares[i]) % kT;
      CHECK(ModDistance(sum, want, kT) <= 1);
    }
  }

  const auto expanded = s.server.DecodeSelector(s.client.EncodeSelector(0));
  const auto rejects = [&](std::vector<std::uint32_t> bad,
                           const PirDatabase* pad) {
    return Throws<std::invalid_argument>(
        [&] { (void)s.server.Respond(expanded, db, bad, pad); });
  };
  CHECK(rejects({7, 2, kPaddingCell, 9, kEmptyCell}, &padding));  // 5 cells
  CHECK(rejects({7, 2, kPaddingCell, 10, kEmptyCell, kEmptyCell}, &padding));
  CHECK(rejects({7, 2, kPaddingCell, 7, kEmptyCell, kEmptyCell}, &padding));
  CHECK(rejects(cells, nullptr));  // a padding cell, no padding element
  const PirParams wider{.num_elements = 1, .element_coeffs = 41};
  const PirDatabase wide_padding(wider, RandomElements(wider, 23));
  CHECK(rejects(cells, &wide_padding));
}

void TestRejectsBadInput() {
  const PirParams params{.num_elements = 10, .element_coeffs = 5};
  Session s(params);
  const PirDatabase db(params, RandomElements(params, 16));
  const auto order = RandomOrder(10, 17);
  const auto expanded = s.server.DecodeSelector(s.client.EncodeSelector(0));

  CHECK(Throws<std::invalid_argument>([] { (void)GridShape({0, 5}); }));
  CHECK(Throws<std::invalid_argument>([] { (void)GridShape({5, 0}); }));
  CHECK(Throws<std::invalid_argument>([] {
    (void)GridShape({.num_elements = 4096 * 4096, .element_coeffs = 1});
  }));
  CHECK(Throws<std::out_of_range>([&] { (void)s.client.EncodeSelector(10); }));

  // Database of the wrong size or with a value >= 2^12.
  CHECK(Throws<std::invalid_argument>(
      [&] { PirDatabase bad(params, std::vector<std::uint32_t>(49, 1)); }));
  CHECK(Throws<std::invalid_argument>([&] {
    std::vector<std::uint32_t> big(50, 1);
    big[3] = 4096;
    PirDatabase bad(params, big);
  }));

  // Order of the wrong size, out of range, or with a repeat.
  CHECK(Throws<std::invalid_argument>([&] {
    (void)s.server.Respond(expanded, db, std::vector<std::uint32_t>(9));
  }));
  CHECK(Throws<std::invalid_argument>([&] {
    auto bad = order;
    bad[0] = 10;
    (void)s.server.Respond(expanded, db, bad);
  }));
  CHECK(Throws<std::invalid_argument>([&] {
    auto bad = order;
    bad[0] = bad[1];
    (void)s.server.Respond(expanded, db, bad);
  }));

  // Database built for other parameters.
  const PirParams other{.num_elements = 10, .element_coeffs = 6};
  const PirDatabase other_db(other, RandomElements(other, 18));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)s.server.Respond(expanded, other_db, order); }));

  // Truncated selector or reply.
  CHECK(Throws<std::invalid_argument>([&] {
    ExpandedSelector bad = expanded;
    bad.layers[0].pop_back();
    (void)s.server.Respond(bad, db, order);
  }));
  CHECK(Throws<std::invalid_argument>([&] {
    Reply empty;
    (void)s.client.DecodeReply(empty);
  }));
  CHECK(Throws<std::invalid_argument>([&] {
    const auto bytes = s.client.EncodeSelector(1).ToBytes();
    (void)s.server.LoadSelector(std::span(bytes).first(1));
  }));

  // HE blocks not built from PirHeParams(), or bad Galois keys.
  HeClient wrong;  // distance parameters
  CHECK(Throws<std::invalid_argument>(
      [&] { PirClient bad(params, wrong, s.client_he1); }));
  CHECK(Throws<std::invalid_argument>([&] {
    PirServer bad(params, s.server_he0, s.server_he1,
                  std::vector<std::uint8_t>(64, 0x5A), s.galois[1]);
  }));
  // Keys made for a 4x3 grid lack what a 7x6 grid needs.
  const PirParams big{.num_elements = 37, .element_coeffs = 5};
  CHECK(Throws<std::invalid_argument>([&] {
    PirServer bad(big, s.server_he0, s.server_he1, s.galois[0], s.galois[1]);
  }));
}

}  // namespace

int main() {
  TestParams();
  TestDecodeSelectorGivesOneHot();
  TestRespondReconstructsUnderShuffle();
  TestSmallAndZeroDatabases();
  TestBytesRoundTrip();
  TestViewMatchesOwner();
  TestRespondOverCells();
  TestRejectsBadInput();
  std::puts("seal_pir_test: all checks passed");
  return 0;
}
