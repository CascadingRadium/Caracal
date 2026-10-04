// Copyright 2021 Ant Group Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified by the Caracal authors, 2026: adapted from OpenPanther's
// customized SealPIR (experimental/panther/protocol/customize_pir/seal_pir.h)
// and restructured into a client/server API over Caracal's HE block.
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/utils/bfv.hpp"
#include "src/utils/he_client.hpp"
#include "src/utils/he_server.hpp"

// Single-element SealPIR whose answer arrives as additive shares (Panther's
// PIR -> secret shares, Pi_PIR2A). The client asks for element i without the
// server learning i; afterwards client share + server share == element i
// (mod 2^12, up to +-1 per value), so neither side sees the element.
//
// Shape (OpenPanther's customized SealPIR):
//  - The database is a 2-D grid of elements, n0 rows x n1 columns; element i
//    sits at row i / n1, column i % n1.
//  - An element is `element_coeffs` values < 2^12, split into slices of N
//    values; each slice of each element is one BFV plaintext.
//  - Two HE layers (PirHeParams): layer 0 selects the row (t = 2^12), layer 1
//    selects the column (t = p, the last prime of layer 0's ciphertext
//    modulus, so a layer-0 ciphertext at its last level is exactly two
//    layer-1 plaintexts).
//
// Who learns what:
//  - EncodedSelector (client -> server): two BFV ciphertexts; reveals
//    nothing about i. The server's work is the same for every i.
//  - Reply (server -> client): the client's share, element - mask, where the
//    server picks the mask freshly at random; reveals nothing about the
//    element.
//  - Galois keys (client -> server, once): public key material.
// Like Panther, the reply's noise is not flooded (circuit privacy is out of
// scope in the semi-honest model).
namespace caracal::pir {

// Polynomial degree and plaintext bits of layer 0 (OpenPanther's demo
// values).
inline constexpr std::size_t kPirPolyDegree = 4096;
inline constexpr std::size_t kPirPlainBits = 12;

// Public PIR parameters, known to both sides.
struct PirParams {
  // Number of database elements (clusters).
  std::size_t num_elements = 0;
  // Values per element, each < 2^kPirPlainBits.
  std::size_t element_coeffs = 0;
};

// HE parameters of the two layers, [0] row selection, [1] column selection.
// Both sides derive the same values. Build one HeClient (client) or HeServer
// (server) per layer from them.
[[nodiscard]] std::array<utils::BfvParams, 2> PirHeParams();

// Grid shape {n0, n1}, n0 * n1 >= num_elements, each in [2, N). Throws
// std::invalid_argument if a parameter is 0 or the grid would not fit.
[[nodiscard]] std::array<std::size_t, 2> GridShape(const PirParams& params);

// Number of N-value slices per element.
[[nodiscard]] std::size_t NumSlices(const PirParams& params);

// The client's request: one ciphertext per layer, each a packed one-hot
// selector (1 at the wanted row, resp. column).
struct EncodedSelector {
  std::array<seal::Ciphertext, 2> layers;

  // SEAL's serialized form, one entry per layer.
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> ToBytes() const;
};

// The server-side expansion of an EncodedSelector: the full one-hot
// selector, one ciphertext per row (layers[0], n0 of them) and per column
// (layers[1], n1 of them), each encrypting 0 or 1 as a constant polynomial.
struct ExpandedSelector {
  std::array<std::vector<seal::Ciphertext>, 2> layers;
};

// The server's answer: two layer-1 ciphertexts per slice.
struct Reply {
  std::vector<seal::Ciphertext> ciphertexts;

  [[nodiscard]] std::vector<std::vector<std::uint8_t>> ToBytes() const;
};

// Respond's output: what goes to the client, and the server's share.
struct Answer {
  Reply for_client;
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
  PirDatabase(PirParams params, std::span<const std::uint32_t> elements);

  [[nodiscard]] const PirParams& params() const noexcept { return params_; }

  // Slice `slice` of element `element`; empty (is_zero) if all its values
  // are 0.
  [[nodiscard]] const seal::Plaintext& plaintext(std::size_t element,
                                                 std::size_t slice) const {
    return plaintexts_[element * num_slices_ + slice];
  }

 private:
  PirParams params_;
  std::size_t num_slices_;
  std::vector<seal::Plaintext> plaintexts_;
};

// Client side. Uses the client's two HE blocks (built from PirHeParams()) for
// keys, encryption and decryption; they must outlive it. Not thread-safe.
class PirClient {
 public:
  // Throws std::invalid_argument if the parameters are invalid or the HE
  // blocks were not built from PirHeParams().
  PirClient(PirParams params, utils::HeClient& layer0, utils::HeClient& layer1);

  [[nodiscard]] const PirParams& params() const noexcept { return params_; }

  // Galois keys of both layers, serialized, to send to the server once per
  // session. They let it expand selectors.
  [[nodiscard]] std::array<std::vector<std::uint8_t>, 2> GaloisKeysBytes();

  // Packs "I want element `index`" into one plaintext per layer (a 1 at the
  // row, resp. column), has the HE block encrypt it, and pre-scales the
  // ciphertext by 2^-l mod q so the server's expansion (which multiplies by
  // 2^l) yields exact 0/1 values. Throws std::out_of_range if
  // index >= num_elements.
  [[nodiscard]] EncodedSelector EncodeSelector(std::size_t index) const;

  // Decrypts a reply twice (layer 1, then the rebuilt layer-0 ciphertext)
  // into the client's share of the element's element_coeffs values, mod
  // 2^12. Throws std::invalid_argument if the reply has the wrong number of
  // ciphertexts.
  [[nodiscard]] std::vector<std::uint32_t> DecodeReply(const Reply& reply);

  // Deserializes a reply received from the server. Throws
  // std::invalid_argument if the bytes are not valid layer-1 ciphertexts.
  [[nodiscard]] Reply LoadReply(
      std::span<const std::vector<std::uint8_t>> bytes) const;

 private:
  PirParams params_;
  std::array<std::size_t, 2> grid_;
  std::array<utils::HeClient*, 2> he_;
};

// Server side. Holds the client's Galois keys and uses the session's two HE
// blocks (built from PirHeParams() with the client's public keys); they must
// outlive it. Immutable after construction, so its methods are safe to call
// from several threads.
class PirServer {
 public:
  // Throws std::invalid_argument if the parameters are invalid, the HE
  // blocks were not built from PirHeParams(), or the Galois keys do not load.
  PirServer(PirParams params, const utils::HeServer& layer0,
            const utils::HeServer& layer1,
            std::span<const std::uint8_t> galois_layer0,
            std::span<const std::uint8_t> galois_layer1);

  [[nodiscard]] const PirParams& params() const noexcept { return params_; }

  // Expands each layer's packed selector back into the full one-hot
  // selector (SealPIR's oblivious query expansion, using the Galois keys).
  // Throws std::invalid_argument if a ciphertext is not a fresh ciphertext
  // of its layer.
  [[nodiscard]] ExpandedSelector DecodeSelector(
      const EncodedSelector& selector) const;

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
  [[nodiscard]] EncodedSelector LoadSelector(
      std::span<const std::vector<std::uint8_t>> bytes) const;

 private:
  [[nodiscard]] std::vector<seal::Ciphertext> Expand(
      const seal::Ciphertext& packed, std::size_t count,
      std::size_t layer) const;

  PirParams params_;
  std::array<std::size_t, 2> grid_;
  std::array<const utils::HeServer*, 2> he_;
  std::array<seal::GaloisKeys, 2> galois_;
  std::array<seal::Evaluator, 2> evaluator_;
};

}  // namespace caracal::pir
