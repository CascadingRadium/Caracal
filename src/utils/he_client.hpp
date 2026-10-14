#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/utils/bfv.hpp"

namespace caracal::utils {

class HeClient {
 public:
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
  [[nodiscard]] int coeff_modulus_bits() const;
  [[nodiscard]] const seal::SEALContext& context() const noexcept {
    return context_;
  }
  [[nodiscard]] const seal::PublicKey& public_key() const noexcept {
    return public_key_;
  }
  [[nodiscard]] std::vector<std::uint8_t> public_key_bytes() const {
    return SaveSeal(public_key_);
  }
  [[nodiscard]] std::vector<std::uint8_t> GaloisKeysBytes(
      std::span<const std::uint32_t> galois_elts);
  [[nodiscard]] seal::Ciphertext Encrypt(
      std::span<const std::uint64_t> coeffs) const;
  [[nodiscard]] std::vector<std::uint64_t> Decrypt(const seal::Ciphertext& ct);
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
