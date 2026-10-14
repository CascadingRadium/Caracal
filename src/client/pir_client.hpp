#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/client/he_client.hpp"
#include "src/common/pir/pir_params.hpp"

// The client's half of SealPIR with secret-shared answers (see
// src/common/pir/pir_params.hpp for the protocol and who learns what).
namespace caracal::client {

// Uses the client's two HE blocks (built from common::pir::PirHeParams()) for
// keys, encryption and decryption; they must outlive it. Not thread-safe.
class PirClient {
 public:
  // Throws std::invalid_argument if the parameters are invalid or the HE
  // blocks were not built from PirHeParams().
  PirClient(common::pir::PirParams params, HeClient& layer0, HeClient& layer1);

  [[nodiscard]] const common::pir::PirParams& params() const noexcept {
    return params_;
  }

  // Galois keys of both layers, serialized, to send to the server once per
  // session. They let it expand selectors.
  [[nodiscard]] std::array<std::vector<std::uint8_t>, 2> GaloisKeysBytes();

  // Packs "I want element `index`" into one plaintext per layer (a 1 at the
  // row, resp. column), has the HE block encrypt it, and pre-scales the
  // ciphertext by 2^-l mod q so the server's expansion (which multiplies by
  // 2^l) yields exact 0/1 values. Throws std::out_of_range if
  // index >= num_elements.
  [[nodiscard]] common::pir::EncodedSelector EncodeSelector(
      std::size_t index) const;

  // Decrypts a reply twice (layer 1, then the rebuilt layer-0 ciphertext)
  // into the client's share of the element's element_coeffs values, mod
  // 2^12. Throws std::invalid_argument if the reply has the wrong number of
  // ciphertexts.
  [[nodiscard]] std::vector<std::uint32_t> DecodeReply(
      const common::pir::Reply& reply);

  // Deserializes a reply received from the server. Throws
  // std::invalid_argument if the bytes are not valid layer-1 ciphertexts.
  [[nodiscard]] common::pir::Reply LoadReply(
      std::span<const std::vector<std::uint8_t>> bytes) const;

 private:
  common::pir::PirParams params_;
  std::array<std::size_t, 2> grid_;
  std::array<HeClient*, 2> he_;
};

}  // namespace caracal::client
