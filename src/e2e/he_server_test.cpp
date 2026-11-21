#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "seal/seal.h"
#include "src/client/he/he.hpp"
#include "src/common/he/bfv.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/server/he/he.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::client::he::HeClient;
using namespace caracal::common::he;
using caracal::common::pir::kMaxDims;
using caracal::server::he::HeServer;

std::uint64_t ModDistance(std::uint64_t a, std::uint64_t b, std::uint64_t t) {
  const std::uint64_t d = (a + t - b) % t;
  return std::min(d, t - d);
}

std::vector<seal::Ciphertext> EncryptQuery(
    const HeClient& he, const std::vector<std::uint32_t>& q) {
  std::vector<seal::Ciphertext> out;
  for (const std::uint32_t v : q) {
    out.push_back(he.Encrypt(std::vector<std::uint64_t>{v}));
  }
  return out;
}

void TestInnerProductsPackAcrossCiphertexts() {
  HeClient client;
  const HeServer server({}, client.public_key_bytes());

  constexpr std::size_t kDims = 128;
  constexpr std::size_t kRows = 3000;
  std::mt19937_64 rng(3);
  std::vector<std::uint32_t> q(kDims), rows(kRows * kDims);
  for (auto& v : q) v = rng() % 256;
  for (auto& v : rows) v = rng() % 256;

  const auto cts = server.InnerProducts(EncryptQuery(client, q), rows, kDims);
  EXPECT(cts.size() == 2);
  for (std::size_t r = 0; r < kRows; ++r) {
    std::uint64_t dot = 0;
    for (std::size_t j = 0; j < kDims; ++j)
      dot += std::uint64_t{q[j]} * rows[r * kDims + j];
    const auto coeffs = client.Decrypt(cts[r / 2048]);
    EXPECT(coeffs[r % 2048] == dot % client.plain_modulus());
  }
}

void TestH2AReconstructs() {
  for (const std::size_t degree : {2048UL, 4096UL}) {
    HeClient client({.poly_degree = degree});
    const HeServer server({.poly_degree = degree}, client.public_key_bytes());
    const std::uint64_t t = client.plain_modulus();

    std::mt19937_64 rng(4);
    std::vector<std::uint64_t> m(degree);
    for (auto& v : m) v = rng() % t;
    std::vector<seal::Ciphertext> cts = {client.Encrypt(m)};

    const auto server_shares = server.H2A(cts, degree);
    EXPECT(server_shares.size() == degree);
    for (std::size_t i = 0; i < degree; ++i) EXPECT(cts[0].data(0)[i] == 0);

    const auto client_shares = client.Decrypt(cts[0]);
    std::size_t exact = 0;
    std::size_t unmasked = 0;
    for (std::size_t i = 0; i < degree; ++i) {
      const std::uint64_t sum = (client_shares[i] + server_shares[i]) % t;
      EXPECT(ModDistance(sum, m[i], t) <= 1);
      exact += (sum == m[i]);
      unmasked += (client_shares[i] == m[i]);
    }
    EXPECT(exact > degree * 9 / 10);
    EXPECT(unmasked <= 2);
  }
}

void TestDistanceSharesLikePanther() {
  HeClient client;
  const HeServer server({}, client.public_key_bytes());
  const std::uint64_t t = client.plain_modulus();

  constexpr std::size_t kDims = 128;
  constexpr std::size_t kRows = 316;
  std::mt19937_64 rng(5);
  std::vector<std::uint32_t> q(kDims), rows(kRows * kDims);
  for (auto& v : q) v = rng() % 256;
  for (auto& v : rows) v = rng() % 256;

  auto cts = server.InnerProducts(EncryptQuery(client, q), rows, kDims);
  const auto ip_server = server.H2A(cts, kRows);
  const auto ip_client = client.Decrypt(cts[0]);

  std::uint64_t q2 = 0;
  for (auto v : q) q2 += std::uint64_t{v} * v;
  for (std::size_t r = 0; r < kRows; ++r) {
    std::uint64_t c2 = 0, dist = 0;
    for (std::size_t j = 0; j < kDims; ++j) {
      const std::uint64_t c = rows[r * kDims + j];
      c2 += c * c;
      const std::int64_t diff = std::int64_t{q[j]} - std::int64_t(c);
      dist += static_cast<std::uint64_t>(diff * diff);
    }
    const std::uint64_t d_client = (q2 - 2 * ip_client[r]) & (t - 1);
    const std::uint64_t d_server =
        (c2 - 2 * std::uint64_t{ip_server[r]}) & (t - 1);
    EXPECT(ModDistance((d_client + d_server) & (t - 1), dist, t) <= 2);
  }
}

void TestDistanceSharesAtMaxDims() {
  HeClient client;
  const HeServer server({}, client.public_key_bytes());
  const std::uint64_t t = client.plain_modulus();

  constexpr std::size_t kRows = 64;
  std::mt19937_64 rng(6);
  std::vector<std::uint32_t> q(kMaxDims, 255), rows(kRows * kMaxDims, 0);
  for (std::size_t r = 1; r < kRows; ++r) {
    for (std::size_t j = 0; j < kMaxDims; ++j) {
      rows[r * kMaxDims + j] = r == 1 ? 255 : rng() % 256;
    }
  }

  auto cts = server.InnerProducts(EncryptQuery(client, q), rows, kMaxDims);
  const auto ip_server = server.H2A(cts, kRows);
  const auto ip_client = client.Decrypt(cts[0]);

  std::uint64_t q2 = 0;
  for (auto v : q) q2 += std::uint64_t{v} * v;
  for (std::size_t r = 0; r < kRows; ++r) {
    std::uint64_t c2 = 0, dist = 0;
    for (std::size_t j = 0; j < kMaxDims; ++j) {
      const std::uint64_t c = rows[r * kMaxDims + j];
      c2 += c * c;
      const std::int64_t diff = std::int64_t{q[j]} - std::int64_t(c);
      dist += static_cast<std::uint64_t>(diff * diff);
    }
    EXPECT(dist < t / 2);
    const std::uint64_t d_client = (q2 - 2 * ip_client[r]) & (t - 1);
    const std::uint64_t d_server =
        (c2 - 2 * std::uint64_t{ip_server[r]}) & (t - 1);
    EXPECT(ModDistance((d_client + d_server) & (t - 1), dist, t) <= 2);
  }
}

void TestZeroRowsGiveZero() {
  HeClient client;
  const HeServer server({}, client.public_key_bytes());
  const std::vector<std::uint32_t> q(4, 7);
  const std::vector<std::uint32_t> rows(4 * 5, 0);
  const auto cts = server.InnerProducts(EncryptQuery(client, q), rows, 4);
  const auto out = client.Decrypt(cts[0]);
  for (std::size_t i = 0; i < 5; ++i) EXPECT(out[i] == 0);
}

void TestRejectsBadInput() {
  HeClient client;
  const HeServer server({}, client.public_key_bytes());
  const auto enc = EncryptQuery(client, {1, 2, 3});

  EXPECT(Throws<std::invalid_argument>([&] {
    (void)server.InnerProducts(enc, std::vector<std::uint32_t>(8, 1), 4);
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)server.InnerProducts(enc, std::vector<std::uint32_t>{}, 3);
  }));
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)server.InnerProducts(enc, std::vector<std::uint32_t>{1, 2, 1u << 29},
                               3);
  }));

  std::vector<seal::Ciphertext> one = {
      client.Encrypt(std::vector<std::uint64_t>{1})};
  EXPECT(Throws<std::invalid_argument>([&] { (void)server.H2A(one, 2049); }));

  HeClient other({.poly_degree = 4096});
  EXPECT(Throws<std::invalid_argument>(
      [&] { HeServer bad({}, other.public_key_bytes()); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { HeServer bad({}, std::vector<std::uint8_t>(100, 0x5A)); }));
}

void TestCiphertextBytesRoundTrip() {
  HeClient client;
  const auto ct = client.Encrypt(std::vector<std::uint64_t>{11, 22, 33});
  const auto bytes = SaveSeal(ct);
  const seal::Ciphertext loaded = LoadCiphertext(client.context(), bytes);
  const auto out = client.Decrypt(loaded);
  EXPECT(out[0] == 11 && out[1] == 22 && out[2] == 33);
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)LoadCiphertext(client.context(), std::vector<std::uint8_t>(64, 1));
  }));
}

void TestCustomParamsGaloisAndEncryptZero() {
  const BfvParams layer0{.poly_degree = 4096,
                         .plain_bits = 12,
                         .coeff_modulus_bits = {24, 36, 37}};
  HeClient client(layer0);
  const HeServer server(layer0, client.public_key_bytes());
  EXPECT(client.plain_modulus() == 4096 && server.plain_modulus() == 4096);

  for (const auto parms_id :
       {client.context().first_parms_id(), client.context().last_parms_id()}) {
    const auto out = client.Decrypt(server.EncryptZero(parms_id));
    EXPECT(std::all_of(out.begin(), out.end(), [](auto c) { return c == 0; }));
  }
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)server.EncryptZero(seal::parms_id_zero); }));

  const std::vector<std::uint32_t> elts = {3};
  const seal::GaloisKeys keys =
      LoadGaloisKeys(server.context(), client.GaloisKeysBytes(elts));
  EXPECT(keys.has_key(3) && !keys.has_key(5));
  const seal::Evaluator evaluator(server.context());
  seal::Ciphertext rotated;
  evaluator.apply_galois(client.Encrypt(std::vector<std::uint64_t>{5, 1}), 3,
                         keys, rotated);
  const auto out = client.Decrypt(rotated);
  EXPECT(out[0] == 5 && out[1] == 0 && out[3] == 1);
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)LoadGaloisKeys(server.context(), std::vector<std::uint8_t>(64, 1));
  }));

  const std::uint64_t p =
      client.context().last_context_data()->parms().coeff_modulus()[0].value();
  const BfvParams layer1{.poly_degree = 4096,
                         .coeff_modulus_bits = {36, 36, 37},
                         .plain_modulus = p};
  HeClient client1(layer1);
  EXPECT(client1.plain_modulus() == p);
  const auto back =
      client1.Decrypt(client1.Encrypt(std::vector<std::uint64_t>{p - 1}));
  EXPECT(back[0] == p - 1);

  EXPECT(Throws<std::invalid_argument>([] {
    HeClient bad({.poly_degree = 4096, .coeff_modulus_bits = {100, 100}});
  }));
  EXPECT(Throws<std::invalid_argument>(
      [] { HeClient bad({.plain_modulus = 1}); }));
}

}  // namespace

int main() {
  TestInnerProductsPackAcrossCiphertexts();
  TestH2AReconstructs();
  TestDistanceSharesLikePanther();
  TestDistanceSharesAtMaxDims();
  TestZeroRowsGiveZero();
  TestRejectsBadInput();
  TestCiphertextBytesRoundTrip();
  TestCustomParamsGaloisAndEncryptZero();
  std::puts("he_server_test: all checks passed");
  return 0;
}
