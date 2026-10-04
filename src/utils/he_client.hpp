// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/utils/bfv.hpp"

namespace caracal::utils {

// The client's homomorphic-encryption instance, set up the way OpenPanther's
// DisClient sets up its own: BFV on Microsoft SEAL at 128-bit security, with
// coefficient encoding: each value occupies one polynomial coefficient (t is
// usually a power of two, which rules out SIMD batching anyway).
//
// It generates the key pair and keeps the secret key. Only the public key is
// meant to leave the client (see public_key_bytes()).
//
// Not copyable or movable. Encrypt() is safe to call concurrently; Decrypt()
// and NoiseBudget() are not.
class HeClient {
 public:
  // Builds the SEAL context and generates a fresh key pair. Throws
  // std::invalid_argument if MakeBfvContext rejects the parameters.
  explicit HeClient(BfvParams params = {});

  HeClient(const HeClient&) = delete;
  HeClient& operator=(const HeClient&) = delete;

  [[nodiscard]] const BfvParams& params() const noexcept { return params_; }
  [[nodiscard]] std::size_t poly_degree() const noexcept {
    return params_.poly_degree;
  }
  [[nodiscard]] std::uint64_t plain_modulus() const noexcept {
    return PlainModulus(params_);
  }
  // Total bit length of the ciphertext modulus q.
  [[nodiscard]] int coeff_modulus_bits() const;

  [[nodiscard]] const seal::SEALContext& context() const noexcept {
    return context_;
  }
  [[nodiscard]] const seal::PublicKey& public_key() const noexcept {
    return public_key_;
  }

  // The public key in SEAL's serialized form, ready to send to the server.
  [[nodiscard]] std::vector<std::uint8_t> public_key_bytes() const {
    return SaveSeal(public_key_);
  }

  // Galois keys for the given Galois elements, in SEAL's serialized (seeded)
  // form, ready to send to the server. They let the server apply the
  // automorphisms x -> x^elt to the client's ciphertexts; like the public key
  // they reveal nothing about the secret key. Not thread-safe.
  [[nodiscard]] std::vector<std::uint8_t> GaloisKeysBytes(
      std::span<const std::uint32_t> galois_elts);

  // Encrypts one polynomial: coeffs[i] becomes coefficient i, the rest are
  // zero. Uses secret-key (symmetric) encryption, as DisClient does for its
  // queries. Throws std::invalid_argument if coeffs has more than N values or
  // any value is >= t.
  [[nodiscard]] seal::Ciphertext Encrypt(
      std::span<const std::uint64_t> coeffs) const;

  // Decrypts to all N coefficients, each in [0, t).
  [[nodiscard]] std::vector<std::uint64_t> Decrypt(const seal::Ciphertext& ct);

  // Remaining noise budget of `ct` in bits; 0 means it no longer decrypts
  // correctly.
  [[nodiscard]] int NoiseBudget(const seal::Ciphertext& ct);

 private:
  BfvParams params_;
  seal::SEALContext context_;
  seal::KeyGenerator keygen_;
  seal::PublicKey public_key_;
  seal::Encryptor encryptor_;
  seal::Decryptor decryptor_;
};

}  // namespace caracal::utils
