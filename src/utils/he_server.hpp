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

// The server's side of BFV: it holds only the client's public key, so it can
// compute on the client's ciphertexts but never decrypt them. Plays the role
// of OpenPanther's DisServer.
//
// Not copyable or movable. All methods are const and safe to call
// concurrently.
class HeServer {
 public:
  // Builds the same SEAL context the client built from `params` and loads
  // the client's serialized public key. Throws std::invalid_argument if the
  // parameters are unsupported or the key does not match them.
  HeServer(BfvParams params, std::span<const std::uint8_t> client_public_key);

  HeServer(const HeServer&) = delete;
  HeServer& operator=(const HeServer&) = delete;

  [[nodiscard]] const BfvParams& params() const noexcept { return params_; }
  [[nodiscard]] std::size_t poly_degree() const noexcept {
    return params_.poly_degree;
  }
  [[nodiscard]] std::uint64_t plain_modulus() const noexcept {
    return PlainModulus(params_);
  }
  [[nodiscard]] const seal::SEALContext& context() const noexcept {
    return context_;
  }

  // A fresh public-key encryption of zero at level `parms_id` (not in NTT
  // form). Adding it to a ciphertext re-randomizes it without changing what
  // it encrypts. Throws std::invalid_argument if `parms_id` is not a level of
  // this context.
  [[nodiscard]] seal::Ciphertext EncryptZero(seal::parms_id_type parms_id) const;

  // Encrypted inner products (OpenPanther DisServer::DoDistanceCmp).
  // enc_query[j] encrypts q_j as a constant polynomial; `rows` is row-major,
  // num_rows x dims, with dims == enc_query.size(). Row r is packed into
  // coefficient r % N of plaintext polynomial g_j, so
  //   sum_j enc_query[j] * g_j
  // encrypts <q, row r> mod t in coefficient r % N of ciphertext r / N.
  // Returns ceil(num_rows / N) ciphertexts. Throws std::invalid_argument if
  // the shapes disagree, `rows` is empty, or a value is >= t.
  [[nodiscard]] std::vector<seal::Ciphertext> InnerProducts(
      std::span<const seal::Ciphertext> enc_query,
      std::span<const std::uint32_t> rows, std::size_t dims) const;

  // H2A: turns ciphertexts into additive shares mod t. Afterwards each
  // ciphertext in `cts` (modified in place) is what the client receives, and
  // the returned vector is the server's share of the first `count`
  // coefficients (coefficient i of ciphertext c is value c * N + i). For each
  // value m,
  //   client's Decrypt(...) + server share == m  (mod t), up to +-1.
  //
  // Method (as in OpenPanther's DisServer::H2A, after Cheetah): add a fresh
  // public-key encryption of zero, switch to the last modulus q', take the
  // first ciphertext component b as the mask, keep round(t * b / q') mod t
  // as the server's share, and send the ciphertext with b set to zero. The
  // client then decrypts m - round(t * b / q'); b is pseudorandom, so the
  // client's share reveals nothing about m or the server's inputs.
  //
  // Throws std::invalid_argument if count > cts.size() * N.
  [[nodiscard]] std::vector<std::uint32_t> H2A(std::vector<seal::Ciphertext>& cts,
                                               std::size_t count) const;

 private:
  BfvParams params_;
  seal::SEALContext context_;
  seal::PublicKey public_key_;
  seal::Encryptor encryptor_;  // public-key only: encrypts zero for H2A
  seal::Evaluator evaluator_;
};

}  // namespace caracal::utils
