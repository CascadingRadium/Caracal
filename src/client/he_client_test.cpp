#include "src/client/he_client.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "seal/seal.h"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::client::HeClient;
using caracal::common::he::BfvParams;

void TestDefaultsArePantherParameters() {
  const HeClient he;
  EXPECT(he.poly_degree() == 2048);
  EXPECT(he.plain_modulus() == (std::uint64_t{1} << 24));
  EXPECT(he.coeff_modulus_bits() == 54);
  EXPECT(he.context().parameters_set());
  EXPECT(he.context().first_context_data()->parms().scheme() ==
         seal::scheme_type::bfv);
  EXPECT(!he.context().first_context_data()->qualifiers().using_batching);
  EXPECT(he.context().first_context_data()->qualifiers().sec_level ==
         seal::sec_level_type::tc128);

  const HeClient he4096({.poly_degree = 4096});
  EXPECT(he4096.poly_degree() == 4096);
  EXPECT(he4096.context().parameters_set());
}

void TestEncryptDecryptRoundTrip() {
  HeClient he;
  std::mt19937_64 rng(1);
  std::vector<std::uint64_t> coeffs(2048);
  for (auto& c : coeffs) {
    c = rng() % he.plain_modulus();
  }
  const seal::Ciphertext ct = he.Encrypt(coeffs);
  EXPECT(he.Decrypt(ct) == coeffs);

  const std::vector<std::uint64_t> short_coeffs = {7, 0, 123456};
  const auto out = he.Decrypt(he.Encrypt(short_coeffs));
  EXPECT(out[0] == 7 && out[2] == 123456 && out[3] == 0 && out[2047] == 0);
}

void TestInnerProductLikePanther() {
  HeClient he;
  seal::Evaluator evaluator(he.context());

  constexpr std::size_t kDims = 128;
  constexpr std::size_t kPoints = 2048;
  std::mt19937_64 rng(2);
  std::vector<std::uint64_t> q(kDims);
  std::vector<std::vector<std::uint64_t>> points(
      kPoints, std::vector<std::uint64_t>(kDims));
  for (auto& v : q) v = rng() % 256;
  for (auto& p : points)
    for (auto& v : p) v = rng() % 256;

  seal::Ciphertext acc;
  for (std::size_t j = 0; j < kDims; ++j) {
    const seal::Ciphertext enc_qj =
        he.Encrypt(std::vector<std::uint64_t>{q[j]});
    seal::Plaintext g(he.poly_degree());
    for (std::size_t i = 0; i < kPoints; ++i) {
      g[i] = points[i][j];
    }
    seal::Ciphertext term;
    evaluator.multiply_plain(enc_qj, g, term);
    if (j == 0) {
      acc = term;
    } else {
      evaluator.add_inplace(acc, term);
    }
  }

  const auto got = he.Decrypt(acc);
  for (std::size_t i = 0; i < kPoints; ++i) {
    std::uint64_t dot = 0;
    for (std::size_t j = 0; j < kDims; ++j) {
      dot += q[j] * points[i][j];
    }
    EXPECT(got[i] == dot % he.plain_modulus());
  }
}

void TestPublicKeyBytesRoundTrip() {
  HeClient he;
  const auto bytes = he.public_key_bytes();
  EXPECT(!bytes.empty());

  seal::PublicKey loaded;
  loaded.load(he.context(),
              reinterpret_cast<const seal::seal_byte*>(bytes.data()),
              bytes.size());
  seal::Encryptor server_side(he.context(), loaded);
  seal::Plaintext plain(he.poly_degree());
  plain[0] = 99;
  plain[5] = 4242;
  seal::Ciphertext ct;
  server_side.encrypt(plain, ct);
  const auto out = he.Decrypt(ct);
  EXPECT(out[0] == 99 && out[5] == 4242);
}

void TestKeysAreFreshPerInstance() {
  HeClient alice;
  HeClient bob;
  std::vector<std::uint64_t> coeffs(16, 1000);
  const auto ct = alice.Encrypt(coeffs);
  EXPECT(alice.Decrypt(ct)[0] == 1000);
  const auto wrong = bob.Decrypt(ct);
  EXPECT(std::vector<std::uint64_t>(wrong.begin(), wrong.begin() + 16) !=
         coeffs);
  EXPECT(alice.public_key_bytes() != bob.public_key_bytes());
}

void TestRejectsBadInput() {
  EXPECT(Throws<std::invalid_argument>(
      [] { HeClient he({.poly_degree = 1024}); }));
  EXPECT(Throws<std::invalid_argument>(
      [] { HeClient he({.poly_degree = 8192}); }));
  EXPECT(Throws<std::invalid_argument>([] { HeClient he({.plain_bits = 1}); }));
  EXPECT(
      Throws<std::invalid_argument>([] { HeClient he({.plain_bits = 33}); }));

  const HeClient he;
  EXPECT(Throws<std::invalid_argument>([&] {
    (void)he.Encrypt(std::vector<std::uint64_t>{he.plain_modulus()});
  }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)he.Encrypt(std::vector<std::uint64_t>(2049, 0)); }));
}

}  // namespace

int main() {
  TestDefaultsArePantherParameters();
  TestEncryptDecryptRoundTrip();
  TestInnerProductLikePanther();
  TestPublicKeyBytesRoundTrip();
  TestKeysAreFreshPerInstance();
  TestRejectsBadInput();
  std::puts("he_client_test: all checks passed");
  return 0;
}
