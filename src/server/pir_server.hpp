#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/common/pir/pir_params.hpp"
#include "src/server/he_server.hpp"

// The server's half of SealPIR with secret-shared answers (see
// src/common/pir/pir_params.hpp for the protocol and who learns what).
namespace caracal::server {

// The server-side expansion of an EncodedSelector: the full one-hot
// selector, one ciphertext per row (layers[0], n0 of them) and per column
// (layers[1], n1 of them), each encrypting 0 or 1 as a constant polynomial.
struct ExpandedSelector {
  std::array<std::vector<seal::Ciphertext>, 2> layers;
};

// Respond's output: what goes to the client, and the server's share.
struct Answer {
  common::pir::Reply for_client;
  // The server's share of each of the element's values, mod 2^12. Stays on
  // the server.
  std::vector<std::uint32_t> server_shares;
};

// The database, packed into layer-0 plaintexts in NTT form, element order
// as given. It depends on no key, so it is built once and shared by every
// session and query. Immutable after construction.
class PirDatabase {
 public:
  // `elements` is row-major, num_elements x element_coeffs. Throws
  // std::invalid_argument if the size does not match, a value is >= 2^12,
  // or the parameters are invalid (see GridShape).
  PirDatabase(common::pir::PirParams params,
              std::span<const std::uint32_t> elements);

  [[nodiscard]] const common::pir::PirParams& params() const noexcept {
    return params_;
  }

  // Slice `slice` of element `element`; empty (is_zero) if all its values
  // are 0.
  [[nodiscard]] const seal::Plaintext& plaintext(std::size_t element,
                                                 std::size_t slice) const {
    return plaintexts_[element * num_slices_ + slice];
  }

 private:
  common::pir::PirParams params_;
  std::size_t num_slices_;
  std::vector<seal::Plaintext> plaintexts_;
};

// Holds the client's Galois keys and uses the session's two HE blocks (built
// from common::pir::PirHeParams() with the client's public keys); they must
// outlive it. Immutable after construction, so its methods are safe to call
// from several threads.
class PirServer {
 public:
  // Throws std::invalid_argument if the parameters are invalid, the HE
  // blocks were not built from PirHeParams(), or the Galois keys do not load.
  PirServer(common::pir::PirParams params, const HeServer& layer0,
            const HeServer& layer1, std::span<const std::uint8_t> galois_layer0,
            std::span<const std::uint8_t> galois_layer1);

  [[nodiscard]] const common::pir::PirParams& params() const noexcept {
    return params_;
  }

  // Expands each layer's packed selector back into the full one-hot
  // selector (SealPIR's oblivious query expansion, using the Galois keys).
  // Throws std::invalid_argument if a ciphertext is not a fresh ciphertext
  // of its layer.
  [[nodiscard]] ExpandedSelector DecodeSelector(
      const common::pir::EncodedSelector& selector) const;

  // Answers an expanded selector over `db`, with grid cell s holding element
  // order[s] (pass the query's shuffle here; identity for none). For each
  // slice: layer-0 dot product over the rows, mod-switch to p and
  // re-randomize, split into two plaintexts, layer-1 dot product over the
  // columns, then PIR2A: mask the reply so the client decrypts
  // element - mask and keep the mask as the server's share.
  // Throws std::invalid_argument if the selector, `db` or `order` do not
  // match the parameters, or `order` is not a permutation.
  [[nodiscard]] Answer Respond(const ExpandedSelector& selector,
                               const PirDatabase& db,
                               std::span<const std::uint32_t> order) const;

  // Deserializes a selector received from the client. Throws
  // std::invalid_argument if the bytes are not one valid ciphertext per
  // layer.
  [[nodiscard]] common::pir::EncodedSelector LoadSelector(
      std::span<const std::vector<std::uint8_t>> bytes) const;

 private:
  [[nodiscard]] std::vector<seal::Ciphertext> Expand(
      const seal::Ciphertext& packed, std::size_t count,
      std::size_t layer) const;

  common::pir::PirParams params_;
  std::array<std::size_t, 2> grid_;
  std::array<const HeServer*, 2> he_;
  std::array<seal::GaloisKeys, 2> galois_;
  std::array<seal::Evaluator, 2> evaluator_;
};

}  // namespace caracal::server
