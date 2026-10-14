#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "seal/seal.h"
#include "src/common/he/bfv.hpp"

// Single-element SealPIR whose answer arrives as additive shares (Panther's
// PIR -> secret shares, Pi_PIR2A). The client asks for element i without the
// server learning i; afterwards client share + server share == element i
// (mod 2^12, up to +-1 per value), so neither side sees the element.
//
// This header is what both sides agree on: the public parameters and the
// messages. The client's half is client::PirClient (src/client/pir_client.hpp),
// the server's half server::PirServer (src/server/pir_server.hpp) over a
// server::index::PirDatabase (src/server/index/pir_database.hpp), which the
// server reads from the index file.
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
namespace caracal::common::pir {

// Polynomial degree and plaintext bits of layer 0 (OpenPanther's demo
// values).
inline constexpr std::size_t kPirPolyDegree = 4096;
inline constexpr std::size_t kPirPlainBits = 12;
inline constexpr std::uint64_t kPirPlainModulus = std::uint64_t{1}
                                                  << kPirPlainBits;
inline constexpr std::array<int, 3> kPirLayer0ModulusBits = {24, 36, 37};
inline constexpr std::array<int, 3> kPirLayer1ModulusBits = {36, 36, 37};

// Public PIR parameters, known to both sides.
struct PirParams {
  // Number of database elements (clusters).
  std::size_t num_elements = 0;
  // Values per element, each < 2^kPirPlainBits.
  std::size_t element_coeffs = 0;
};

// HE parameters of the two layers, [0] row selection, [1] column selection.
// Both sides derive the same values. Build one client::HeClient (client) or
// server::HeServer (server) per layer from them.
[[nodiscard]] std::array<he::BfvParams, 2> PirHeParams();

// Grid shape {n0, n1}, n0 * n1 >= num_elements, each in [2, N). Throws
// std::invalid_argument if a parameter is 0 or the grid would not fit.
[[nodiscard]] std::array<std::size_t, 2> GridShape(const PirParams& params);

// Number of N-value slices per element.
[[nodiscard]] std::size_t NumSlices(const PirParams& params);

// ceil(log2(m)) for m >= 1: the expansion rounds for a grid dimension of m.
[[nodiscard]] std::size_t LogCeil(std::size_t m);

// Galois elements (N + 2^i) / 2^i, i < ceil(log2(m)): what expanding a
// selector into m ciphertexts needs. The client makes keys for them, the
// server checks it got them.
[[nodiscard]] std::vector<std::uint32_t> GaloisElements(std::size_t m);

// Throws std::invalid_argument naming `who` unless `context` was built from
// PirHeParams()[layer].
void CheckLayer(const seal::SEALContext& context, std::size_t layer,
                const char* who);

// The client's request: one ciphertext per layer, each a packed one-hot
// selector (1 at the wanted row, resp. column).
struct EncodedSelector {
  std::array<seal::Ciphertext, 2> layers;

  // SEAL's serialized form, one entry per layer.
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> ToBytes() const;
};

// The server's answer: two layer-1 ciphertexts per slice.
struct Reply {
  std::vector<seal::Ciphertext> ciphertexts;

  [[nodiscard]] std::vector<std::vector<std::uint8_t>> ToBytes() const;
};

}  // namespace caracal::common::pir
