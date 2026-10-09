// SPDX-License-Identifier: Apache-2.0
#include "src/utils/he_client.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "seal/seal.h"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::utils::BfvParams;
using caracal::utils::HeClient;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

// The defaults must be Panther's Table 6 distance parameters.
void TestDefaultsArePantherParameters() {
  const HeClient he;
  CHECK(he.poly_degree() == 2048);
  CHECK(he.plain_modulus() == (std::uint64_t{1} << 24));
  CHECK(he.coeff_modulus_bits() == 54);
  CHECK(he.context().parameters_set());
  CHECK(he.context().first_context_data()->parms().scheme() ==
        seal::scheme_type::bfv);
  // t = 2^24 is not prime, so SIMD batching is off: coefficient encoding.
  CHECK(!he.context().first_context_data()->qualifiers().using_batching);
  CHECK(he.context().first_context_data()->qualifiers().sec_level ==
        seal::sec_level_type::tc128);

  const HeClient he4096({.poly_degree = 4096});
  CHECK(he4096.poly_degree() == 4096);
  CHECK(he4096.context().parameters_set());
}

void TestEncryptDecryptRoundTrip() {
  HeClient he;
  std::mt19937_64 rng(1);
  std::vector<std::uint64_t> coeffs(2048);
  for (auto& c : coeffs) {
    c = rng() % he.plain_modulus();
  }
  const seal::Ciphertext ct = he.Encrypt(coeffs);
  CHECK(he.NoiseBudget(ct) > 0);
  CHECK(he.Decrypt(ct) == coeffs);

  // Fewer than N coefficients: the rest decrypt to zero.
  const std::vector<std::uint64_t> short_coeffs = {7, 0, 123456};
  const auto out = he.Decrypt(he.Encrypt(short_coeffs));
  CHECK(out[0] == 7 && out[2] == 123456 && out[3] == 0 && out[2047] == 0);
}

// Panther's distance trick (step 2): Enc(q_j) as constant polynomials, the
// server's points packed as plaintext polynomials g_j = sum_i p_i[j] x^i.
// Then sum_j Enc(q_j) * g_j decrypts to <q, p_i> in coefficient i.
void TestInnerProductLikePanther() {
  HeClient he;
  seal::Evaluator evaluator(he.context());  // what the server would hold

  constexpr std::size_t kDims = 128;
  constexpr std::size_t kPoints = 2048;  // fills all N coefficients
  std::mt19937_64 rng(2);
  // 8-bit quantized values, as in Panther: <q, p> < 128 * 255^2 < 2^24.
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

  CHECK(he.NoiseBudget(acc) > 0);
  const auto got = he.Decrypt(acc);
  for (std::size_t i = 0; i < kPoints; ++i) {
    std::uint64_t dot = 0;
    for (std::size_t j = 0; j < kDims; ++j) {
      dot += q[j] * points[i][j];
    }
    CHECK(got[i] == dot % he.plain_modulus());
  }
}

// The serialized public key loads on the other side and encrypts correctly.
void TestPublicKeyBytesRoundTrip() {
  HeClient he;
  const auto bytes = he.public_key_bytes();
  CHECK(!bytes.empty());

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
  CHECK(out[0] == 99 && out[5] == 4242);
}

void TestKeysAreFreshPerInstance() {
  HeClient alice;
  HeClient bob;
  std::vector<std::uint64_t> coeffs(16, 1000);
  const auto ct = alice.Encrypt(coeffs);
  CHECK(alice.Decrypt(ct)[0] == 1000);
  // Bob's secret key is different, so Alice's ciphertext is garbage to him.
  const auto wrong = bob.Decrypt(ct);
  CHECK(std::vector<std::uint64_t>(wrong.begin(), wrong.begin() + 16) !=
        coeffs);
  CHECK(alice.public_key_bytes() != bob.public_key_bytes());
}

void TestRejectsBadInput() {
  CHECK(Throws<std::invalid_argument>(
      [] { HeClient he({.poly_degree = 1024}); }));
  CHECK(Throws<std::invalid_argument>(
      [] { HeClient he({.poly_degree = 8192}); }));
  CHECK(Throws<std::invalid_argument>([] { HeClient he({.plain_bits = 1}); }));
  CHECK(Throws<std::invalid_argument>([] { HeClient he({.plain_bits = 33}); }));

  const HeClient he;
  CHECK(Throws<std::invalid_argument>([&] {
    (void)he.Encrypt(std::vector<std::uint64_t>{he.plain_modulus()});
  }));
  CHECK(Throws<std::invalid_argument>(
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
