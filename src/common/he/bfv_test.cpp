#include "src/common/he/bfv.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "seal/seal.h"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::common::he::BfvParams;
using caracal::common::he::LoadCiphertext;
using caracal::common::he::LoadGaloisKeys;
using caracal::common::he::LoadPublicKey;
using caracal::common::he::MakeBfvContext;
using caracal::common::he::PlainModulus;
using caracal::common::he::SaveSeal;
using caracal::common::he::ScaleRound;

void TestPlainModulus() {
  EXPECT(PlainModulus({}) == (std::uint64_t{1} << 29));
  EXPECT(PlainModulus({.plain_bits = 12}) == 4096);
  EXPECT(PlainModulus({.plain_bits = 12, .plain_modulus = 65537}) == 65537);
}

void TestScaleRound() {
  EXPECT(ScaleRound(0, 16, 100) == 0);
  EXPECT(ScaleRound(3, 16, 100) == 0);
  EXPECT(ScaleRound(4, 16, 100) == 1);
  EXPECT(ScaleRound(50, 16, 100) == 8);
  EXPECT(ScaleRound(97, 16, 100) == 0);

  const std::uint64_t q = (std::uint64_t{1} << 54) - 33;
  const std::uint64_t t = std::uint64_t{1} << 29;
  EXPECT(ScaleRound(q >> 1, t, q) == t / 2);
  EXPECT(ScaleRound(q - 1, t, q) == 0);
}

void TestDefaultContext() {
  const seal::SEALContext context = MakeBfvContext({});
  EXPECT(context.parameters_set());
  const auto& data = *context.key_context_data();
  EXPECT(data.parms().poly_modulus_degree() == 2048);
  EXPECT(data.parms().coeff_modulus().size() == 1);
  EXPECT(data.total_coeff_modulus_bit_count() == 54);
  EXPECT(data.parms().plain_modulus().value() == (std::uint64_t{1} << 29));
}

void TestRejectsBadParams() {
  const auto rejects = [](const BfvParams& params) {
    return Throws<std::invalid_argument>([&] { (void)MakeBfvContext(params); });
  };
  EXPECT(rejects({.poly_degree = 1024}));
  EXPECT(rejects({.poly_degree = 8192}));
  EXPECT(rejects({.plain_bits = 1}));
  EXPECT(rejects({.plain_bits = 33}));
  EXPECT(rejects({.plain_modulus = 1}));
  EXPECT(rejects({.plain_modulus = (std::uint64_t{1} << 32) + 1}));
  EXPECT(rejects({.coeff_modulus_bits = {61}}));
  EXPECT(rejects({.coeff_modulus_bits = {60, 60, 60}}));
  EXPECT(MakeBfvContext({.plain_bits = 2}).parameters_set());
  EXPECT(MakeBfvContext({.plain_bits = 32}).parameters_set());
}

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
  plain[7] = (std::uint64_t{1} << 29) - 1;
  seal::Ciphertext ct;
  encryptor.encrypt(plain, ct);

  const seal::Ciphertext loaded = LoadCiphertext(context, SaveSeal(ct));
  seal::Decryptor decryptor(context, keygen.secret_key());
  seal::Plaintext out;
  decryptor.decrypt(loaded, out);
  EXPECT(out[0] == 12345);
  EXPECT(out[7] == (std::uint64_t{1} << 29) - 1);
}

void TestGaloisKeysRoundTrip() {
  const seal::SEALContext context = MakeBfvContext({.poly_degree = 4096});
  seal::KeyGenerator keygen(context);
  seal::GaloisKeys keys;
  keygen.create_galois_keys(std::vector<std::uint32_t>{3}, keys);
  const seal::GaloisKeys loaded = LoadGaloisKeys(context, SaveSeal(keys));
  EXPECT(loaded.has_key(3));
  EXPECT(!loaded.has_key(5));
}

void TestLoadRejectsBadBytes() {
  const seal::SEALContext context = MakeBfvContext({});
  const std::vector<std::uint8_t> garbage(64, 0xAB);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)LoadCiphertext(context, garbage); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)LoadPublicKey(context, garbage); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)LoadGaloisKeys(context, garbage); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)LoadCiphertext(context, std::vector<std::uint8_t>{}); }));

  const seal::SEALContext other = MakeBfvContext({.poly_degree = 4096});
  seal::KeyGenerator keygen(other);
  seal::PublicKey public_key;
  keygen.create_public_key(public_key);
  seal::Encryptor encryptor(other, public_key);
  seal::Ciphertext ct;
  encryptor.encrypt(seal::Plaintext(4096), ct);
  EXPECT(Throws<std::invalid_argument>(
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
