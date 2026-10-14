#include "src/common/he/bfv.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

using caracal::common::he::BfvParams;
using caracal::common::he::LoadCiphertext;
using caracal::common::he::LoadGaloisKeys;
using caracal::common::he::LoadPublicKey;
using caracal::common::he::MakeBfvContext;
using caracal::common::he::PlainModulus;
using caracal::common::he::SaveSeal;
using caracal::common::he::ScaleRound;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

void TestPlainModulus() {
  CHECK(PlainModulus({}) == (std::uint64_t{1} << 24));
  CHECK(PlainModulus({.plain_bits = 12}) == 4096);
  // An explicit t wins over plain_bits.
  CHECK(PlainModulus({.plain_bits = 12, .plain_modulus = 65537}) == 65537);
}

// round(x * t / q) mod t.
void TestScaleRound() {
  // t = 16, q = 100: x * 0.16, rounded.
  CHECK(ScaleRound(0, 16, 100) == 0);
  CHECK(ScaleRound(3, 16, 100) == 0);   // 0.48
  CHECK(ScaleRound(4, 16, 100) == 1);   // 0.64
  CHECK(ScaleRound(50, 16, 100) == 8);  // 8.0
  CHECK(ScaleRound(97, 16, 100) == 0);  // 15.52 rounds to 16 = 0 mod t

  // Panther's sizes: x * t overflows 64 bits, so the product must be wider.
  const std::uint64_t q = (std::uint64_t{1} << 54) - 33;
  const std::uint64_t t = std::uint64_t{1} << 24;
  CHECK(ScaleRound(q >> 1, t, q) == t / 2);
  CHECK(ScaleRound(q - 1, t, q) == 0);
}

// Defaults are Panther's distance parameters: N = 2048, one 54-bit prime,
// t = 2^24.
void TestDefaultContext() {
  const seal::SEALContext context = MakeBfvContext({});
  CHECK(context.parameters_set());
  const auto& data = *context.key_context_data();
  CHECK(data.parms().poly_modulus_degree() == 2048);
  CHECK(data.parms().coeff_modulus().size() == 1);
  CHECK(data.total_coeff_modulus_bit_count() == 54);
  CHECK(data.parms().plain_modulus().value() == (std::uint64_t{1} << 24));
}

void TestRejectsBadParams() {
  const auto rejects = [](const BfvParams& params) {
    return Throws<std::invalid_argument>([&] { (void)MakeBfvContext(params); });
  };
  CHECK(rejects({.poly_degree = 1024}));
  CHECK(rejects({.poly_degree = 8192}));
  CHECK(rejects({.plain_bits = 1}));
  CHECK(rejects({.plain_bits = 33}));
  CHECK(rejects({.plain_modulus = 1}));
  CHECK(rejects({.plain_modulus = (std::uint64_t{1} << 32) + 1}));
  // Not a valid prime size for SEAL.
  CHECK(rejects({.coeff_modulus_bits = {61}}));
  // Valid primes, but too large a modulus for 128-bit security at N = 2048.
  CHECK(rejects({.coeff_modulus_bits = {60, 60, 60}}));
  // Edges of the allowed ranges are accepted.
  CHECK(MakeBfvContext({.plain_bits = 2}).parameters_set());
  CHECK(MakeBfvContext({.plain_bits = 32}).parameters_set());
}

// Save, load against the same parameters, decrypt: the value survives.
void TestCiphertextAndPublicKeyRoundTrip() {
  const seal::SEALContext context = MakeBfvContext({});
  seal::KeyGenerator keygen(context);
  seal::PublicKey public_key;
  keygen.create_public_key(public_key);

  const seal::PublicKey loaded_key =
      LoadPublicKey(context, SaveSeal(public_key));
  seal::Encryptor encryptor(context, loaded_key);
  seal::Plaintext plain(2048);
  plain[0] = 12345;
  plain[7] = (std::uint64_t{1} << 24) - 1;
  seal::Ciphertext ct;
  encryptor.encrypt(plain, ct);

  const seal::Ciphertext loaded = LoadCiphertext(context, SaveSeal(ct));
  seal::Decryptor decryptor(context, keygen.secret_key());
  seal::Plaintext out;
  decryptor.decrypt(loaded, out);
  CHECK(out[0] == 12345);
  CHECK(out[7] == (std::uint64_t{1} << 24) - 1);
}

// N = 4096: SEAL's default modulus there has several primes, which key
// switching (and so Galois keys) needs.
void TestGaloisKeysRoundTrip() {
  const seal::SEALContext context = MakeBfvContext({.poly_degree = 4096});
  seal::KeyGenerator keygen(context);
  seal::GaloisKeys keys;
  keygen.create_galois_keys(std::vector<std::uint32_t>{3}, keys);
  const seal::GaloisKeys loaded = LoadGaloisKeys(context, SaveSeal(keys));
  CHECK(loaded.has_key(3));
  CHECK(!loaded.has_key(5));
}

void TestLoadRejectsBadBytes() {
  const seal::SEALContext context = MakeBfvContext({});
  const std::vector<std::uint8_t> garbage(64, 0xAB);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)LoadCiphertext(context, garbage); }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)LoadPublicKey(context, garbage); }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)LoadGaloisKeys(context, garbage); }));
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)LoadCiphertext(context, std::vector<std::uint8_t>{}); }));

  // A valid ciphertext of other parameters does not load.
  const seal::SEALContext other = MakeBfvContext({.poly_degree = 4096});
  seal::KeyGenerator keygen(other);
  seal::PublicKey public_key;
  keygen.create_public_key(public_key);
  seal::Encryptor encryptor(other, public_key);
  seal::Ciphertext ct;
  encryptor.encrypt(seal::Plaintext(4096), ct);
  CHECK(Throws<std::invalid_argument>(
      [&] { (void)LoadCiphertext(context, SaveSeal(ct)); }));
}

}  // namespace

int main() {
  TestPlainModulus();
  TestScaleRound();
  TestDefaultContext();
  TestRejectsBadParams();
  TestCiphertextAndPublicKeyRoundTrip();
  TestGaloisKeysRoundTrip();
  TestLoadRejectsBadBytes();
  std::puts("bfv_test: all checks passed");
  return 0;
}
