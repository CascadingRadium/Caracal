#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/common/he/bfv.hpp"

namespace caracal::server::he {

class HeServer {
 public:
  HeServer(common::he::BfvParams params,
           std::span<const std::uint8_t> client_public_key);
  HeServer(const HeServer&) = delete;
  HeServer& operator=(const HeServer&) = delete;

  [[nodiscard]] const common::he::BfvParams& params() const noexcept {
    return params_;
  }
  [[nodiscard]] std::size_t poly_degree() const noexcept {
    return params_.poly_degree;
  }
  [[nodiscard]] std::uint64_t plain_modulus() const noexcept {
    return common::he::PlainModulus(params_);
  }
  [[nodiscard]] const seal::SEALContext& context() const noexcept {
    return context_;
  }
  [[nodiscard]] seal::Ciphertext EncryptZero(
      seal::parms_id_type parms_id) const;
  [[nodiscard]] std::vector<seal::Ciphertext> InnerProducts(
      std::span<const seal::Ciphertext> enc_query,
      std::span<const std::uint32_t> rows, std::size_t dims) const;
  [[nodiscard]] std::vector<std::uint32_t> H2A(
      std::vector<seal::Ciphertext>& cts, std::size_t count) const;

 private:
  common::he::BfvParams params_;
  seal::SEALContext context_;
  seal::PublicKey public_key_;
  seal::Encryptor encryptor_;
  seal::Evaluator evaluator_;
};

}  // namespace caracal::server::he
