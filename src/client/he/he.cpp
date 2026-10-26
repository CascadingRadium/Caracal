#include "src/client/he/he.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

namespace caracal::client::he {

using common::he::BfvParams;
using common::he::MakeBfvContext;
using common::he::SaveSeal;

namespace {

seal::PublicKey MakePublicKey(const seal::KeyGenerator& keygen) {
  seal::PublicKey key;
  keygen.create_public_key(key);
  return key;
}

}  // namespace

HeClient::HeClient(BfvParams params)
    : params_(params),
      context_(MakeBfvContext(params)),
      keygen_(context_),
      public_key_(MakePublicKey(keygen_)),
      encryptor_(context_, public_key_),
      decryptor_(context_, keygen_.secret_key()) {
  encryptor_.set_secret_key(keygen_.secret_key());
}

int HeClient::coeff_modulus_bits() const {
  return context_.key_context_data()->total_coeff_modulus_bit_count();
}

std::vector<std::uint8_t> HeClient::GaloisKeysBytes(
    std::span<const std::uint32_t> galois_elts) {
  const std::vector<std::uint32_t> elts(galois_elts.begin(), galois_elts.end());
  try {
    return SaveSeal(keygen_.create_galois_keys(elts));
  } catch (const std::exception& e) {
    throw std::invalid_argument(
        std::string("HeClient::GaloisKeysBytes: bad Galois element: ") +
        e.what());
  }
}

seal::Ciphertext HeClient::Encrypt(
    std::span<const std::uint64_t> coeffs) const {
  if (coeffs.size() > params_.poly_degree) {
    throw std::invalid_argument("HeClient::Encrypt: more coefficients than N");
  }
  seal::Plaintext plain(params_.poly_degree);
  for (std::size_t i = 0; i < coeffs.size(); ++i) {
    if (coeffs[i] >= plain_modulus()) {
      throw std::invalid_argument("HeClient::Encrypt: coefficient >= t");
    }
    plain[i] = coeffs[i];
  }
  seal::Ciphertext ct;
  encryptor_.encrypt_symmetric(plain, ct);
  return ct;
}

std::vector<std::uint64_t> HeClient::Decrypt(const seal::Ciphertext& ct) {
  seal::Plaintext plain;
  decryptor_.decrypt(ct, plain);
  std::vector<std::uint64_t> coeffs(params_.poly_degree, 0);
  const std::size_t n = std::min(plain.coeff_count(), coeffs.size());
  for (std::size_t i = 0; i < n; ++i) {
    coeffs[i] = plain[i];
  }
  return coeffs;
}

}  // namespace caracal::client::he
