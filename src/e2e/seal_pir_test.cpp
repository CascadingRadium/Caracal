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
#include "src/client/he/he.hpp"
#include "src/client/pir/pir.hpp"
#include "src/common/he/bfv.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/pir/pir.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using namespace caracal::client::pir;
using namespace caracal::common::pir;
using namespace caracal::server::pir;
using caracal::client::he::HeClient;
using caracal::common::he::BfvParams;
using caracal::server::he::HeServer;
using caracal::server::index::PirDatabase;
using caracal::server::index::PirEncoder;

constexpr std::uint64_t kT = std::uint64_t{1} << kPirPlainBits;

std::uint64_t ModDistance(std::uint64_t a, std::uint64_t b, std::uint64_t t) {
  const std::uint64_t d = (a + t - b) % t;
  return std::min(d, t - d);
}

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
  EXPECT(he[0].poly_degree == 4096 && he[1].poly_degree == 4096);
  EXPECT(caracal::common::he::PlainModulus(he[0]) == kT);
  const std::uint64_t p = caracal::common::he::PlainModulus(he[1]);
  EXPECT(p > (1U << 23) && p < (1U << 24));
  const seal::SEALContext c0 = caracal::common::he::MakeBfvContext(he[0]);
  EXPECT(c0.last_context_data()->parms().coeff_modulus().front().value() == p);

  EXPECT((GridShape({.num_elements = 316, .element_coeffs = 1}) ==
          std::array<std::size_t, 2>{18, 18}));
  EXPECT((GridShape({.num_elements = 37, .element_coeffs = 1}) ==
          std::array<std::size_t, 2>{7, 6}));
  EXPECT((GridShape({.num_elements = 1, .element_coeffs = 1}) ==
          std::array<std::size_t, 2>{2, 2}));
  EXPECT(NumSlices({.num_elements = 1, .element_coeffs = 4096}) == 1);
  EXPECT(NumSlices({.num_elements = 1, .element_coeffs = 4097}) == 2);
}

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
      EXPECT(expanded.layers[layer].size() == grid[layer]);
      for (std::size_t j = 0; j < grid[layer]; ++j) {
        const auto coeffs = he[layer]->Decrypt(expanded.layers[layer][j]);
        EXPECT(coeffs[0] == (j == want[layer] ? 1U : 0U));
        EXPECT(std::all_of(coeffs.begin() + 1, coeffs.end(),
                           [](std::uint64_t c) { return c == 0; }));
      }
    }
  }
}

void TestRespondReconstructsUnderShuffle() {
  const PirParams params{.num_elements = 37, .element_coeffs = 5000};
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
    EXPECT(answer.for_client.ciphertexts.size() == 2 * NumSlices(params));
    EXPECT(answer.server_shares.size() == len);
    const auto client_share = s.client.DecodeReply(answer.for_client);
    EXPECT(client_share.size() == len);

    std::size_t unmasked = 0;
    for (std::size_t i = 0; i < len; ++i) {
      const std::uint64_t want = elements[order[index] * len + i];
      const std::uint64_t sum =
          (client_share[i] + answer.server_shares[i]) % kT;
      EXPECT(ModDistance(sum, want, kT) <= 1);
      exact += (sum == want);
      unmasked += (client_share[i] == want);
      ++total;
    }
    EXPECT(unmasked < len / 100);
  }
  std::printf("PIR2A: %zu of %zu values exact, the rest off by 1\n", exact,
              total);
  EXPECT(exact > total * 9 / 10);
}

void TestSmallAndZeroDatabases() {
  for (const std::size_t num : {1UL, 4UL}) {
    const PirParams params{.num_elements = num, .element_coeffs = 3};
    Session s(params);
    std::vector<std::uint32_t> elements(num * 3, 0);
    if (num > 1) elements[3] = 7;
    const PirDatabase db(params, elements);
    const auto order = RandomOrder(num, 13);
    for (std::size_t index = 0; index < num; ++index) {
      const Answer answer = s.server.Respond(
          s.server.DecodeSelector(s.client.EncodeSelector(index)), db, order);
      const auto share = s.client.DecodeReply(answer.for_client);
      for (std::size_t i = 0; i < 3; ++i) {
        const std::uint64_t sum = (share[i] + answer.server_shares[i]) % kT;
        EXPECT(ModDistance(sum, elements[order[index] * 3 + i], kT) <= 1);
      }
    }
  }
}

void TestBytesRoundTrip() {
  const PirParams params{.num_elements = 10, .element_coeffs = 50};
  Session s(params);
  const auto elements = RandomElements(params, 14);
  const PirDatabase db(params, elements);
  const auto order = RandomOrder(params.num_elements, 15);

  const auto selector_bytes = s.client.EncodeSelector(6).ToBytes();
  EXPECT(selector_bytes.size() == 2);
  const Answer answer = s.server.Respond(
      s.server.DecodeSelector(s.server.LoadSelector(selector_bytes)), db,
      order);
  const auto direct = s.client.DecodeReply(answer.for_client);
  const auto loaded =
      s.client.DecodeReply(s.client.LoadReply(answer.for_client.ToBytes()));
  EXPECT(direct == loaded);
  for (std::size_t i = 0; i < params.element_coeffs; ++i) {
    const std::uint64_t sum = (loaded[i] + answer.server_shares[i]) % kT;
    EXPECT(ModDistance(sum, elements[order[6] * 50 + i], kT) <= 1);
  }
}

void TestViewMatchesOwner() {
  const PirParams params{.num_elements = 10, .element_coeffs = 50};
  Session s(params);
  const auto elements = RandomElements(params, 19);
  const PirEncoder encoder;
  const std::size_t element_words = encoder.slice_words();
  std::vector<std::uint64_t> words(params.num_elements * element_words);
  for (std::size_t e = 0; e < params.num_elements; ++e) {
    encoder.Encode(std::span(elements).subspan(e * 50, 50),
                   std::span(words).subspan(e * element_words, element_words));
  }
  const PirDatabase view(params, words);
  const auto order = RandomOrder(params.num_elements, 20);

  const Answer answer = s.server.Respond(
      s.server.DecodeSelector(s.client.EncodeSelector(3)), view, order);
  const auto share = s.client.DecodeReply(answer.for_client);
  for (std::size_t i = 0; i < params.element_coeffs; ++i) {
    const std::uint64_t sum = (share[i] + answer.server_shares[i]) % kT;
    EXPECT(ModDistance(sum, elements[order[3] * 50 + i], kT) <= 1);
  }

  EXPECT(Throws<std::invalid_argument>([&] {
    PirDatabase bad(params, std::span(words).first(words.size() - 1));
  }));
}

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
      EXPECT(ModDistance(sum, want, kT) <= 1);
    }
  }

  const auto expanded = s.server.DecodeSelector(s.client.EncodeSelector(0));
  const auto rejects = [&](std::vector<std::uint32_t> bad,
                           const PirDatabase* pad) {
    return Throws<std::invalid_argument>(
        [&] { (void)s.server.Respond(expanded, db, bad, pad); });
  };
  EXPECT(rejects({7, 2, kPaddingCell, 9, kEmptyCell}, &padding));
  EXPECT(rejects({7, 2, kPaddingCell, 10, kEmptyCell, kEmptyCell}, &padding));
  EXPECT(rejects({7, 2, kPaddingCell, 7, kEmptyCell, kEmptyCell}, &padding));
  EXPECT(rejects(cells, nullptr));
  const PirParams wider{.num_elements = 1, .element_coeffs = 41};
  const PirDatabase wide_padding(wider, RandomElements(wider, 23));
  EXPECT(rejects(cells, &wide_padding));
}

void TestRejectsBadInput() {
  const PirParams params{.num_elements = 10, .element_coeffs = 5};
  Session s(params);
  const PirDatabase db(params, RandomElements(params, 16));
  const auto order = RandomOrder(10, 17);
  const auto expanded = s.server.DecodeSelector(s.client.EncodeSelector(0));

  EXPECT(Throws<std::invalid_argument>([] { (void)GridShape({0, 5}); }));
  EXPECT(Throws<std::invalid_argument>([] { (void)GridShape({5, 0}); }));
  EXPECT(Throws<std::invalid_argument>([] {
    (void)GridShape({.num_elements = 4096 * 4096, .element_coeffs = 1});
  }));
  EXPECT(Throws<std::out_of_range>([&] { (void)s.client.EncodeSelector(10); }));

  EXPECT(Throws<std::invalid_argument>(
      [&] { PirDatabase bad(params, std::vector<std::uint32_t>(49, 1)); }));
  EXPECT(Throws<std::invalid_argument>([&] {
    std::vector<std::uint32_t> big(50, 1);
    big[3] = 4096;
    PirDatabase bad(params, big);
  }));

  EXPECT(Throws<std::invalid_argument>([&] {
    (void)s.server.Respond(expanded, db, std::vector<std::uint32_t>(9));
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    auto bad = order;
    bad[0] = 10;
    (void)s.server.Respond(expanded, db, bad);
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    auto bad = order;
    bad[0] = bad[1];
    (void)s.server.Respond(expanded, db, bad);
  }));

  const PirParams other{.num_elements = 10, .element_coeffs = 6};
  const PirDatabase other_db(other, RandomElements(other, 18));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)s.server.Respond(expanded, other_db, order); }));

  EXPECT(Throws<std::invalid_argument>([&] {
    ExpandedSelector bad = expanded;
    bad.layers[0].pop_back();
    (void)s.server.Respond(bad, db, order);
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    Reply empty;
    (void)s.client.DecodeReply(empty);
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    const auto bytes = s.client.EncodeSelector(1).ToBytes();
    (void)s.server.LoadSelector(std::span(bytes).first(1));
  }));

  HeClient wrong;
  EXPECT(Throws<std::invalid_argument>(
      [&] { PirClient bad(params, wrong, s.client_he1); }));
  EXPECT(Throws<std::invalid_argument>([&] {
    PirServer bad(params, s.server_he0, s.server_he1,
                  std::vector<std::uint8_t>(64, 0x5A), s.galois[1]);
  }));
  const PirParams big{.num_elements = 37, .element_coeffs = 5};
  EXPECT(Throws<std::invalid_argument>([&] {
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
