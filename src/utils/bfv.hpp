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

// BFV setup shared by both parties, plus SEAL object (de)serialization for
// sending HE data over a channel.
namespace caracal::utils {

// BFV parameters. The defaults are Panther's distance-computation parameters
// (paper Table 6; OpenPanther's DisClient/DisServer): N = 2048, ciphertext
// modulus q = SEAL's BFVDefault for N (one 54-bit prime at N = 2048), and
// plaintext modulus t = 2^24.
struct BfvParams {
  // Polynomial degree N. OpenPanther supports 2048 and 4096.
  std::size_t poly_degree = 2048;
  // t = 2^plain_bits. Kept within [2, 32] because shares are uint32 values.
  std::size_t plain_bits = 24;
};

// The SEAL context for `params`, at 128-bit security. Client and server build
// it from the same parameters, so their contexts match. Throws
// std::invalid_argument if poly_degree is not 2048 or 4096, plain_bits is
// outside [2, 32], or SEAL rejects the parameters.
[[nodiscard]] seal::SEALContext MakeBfvContext(const BfvParams& params);

// SEAL's serialized form of `object` (a Ciphertext, PublicKey, ...).
template <typename SealObject>
[[nodiscard]] std::vector<std::uint8_t> SaveSeal(const SealObject& object) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(object.save_size()));
  const auto written = object.save(
      reinterpret_cast<seal::seal_byte*>(bytes.data()), bytes.size());
  bytes.resize(static_cast<std::size_t>(written));
  return bytes;
}

// Deserializes and validates against `context`. Throw std::invalid_argument
// if the bytes are not a valid object for that context.
[[nodiscard]] seal::Ciphertext LoadCiphertext(const seal::SEALContext& context,
                                              std::span<const std::uint8_t> bytes);
[[nodiscard]] seal::PublicKey LoadPublicKey(const seal::SEALContext& context,
                                            std::span<const std::uint8_t> bytes);

}  // namespace caracal::utils
