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
// plaintext modulus t = 2^24. PIR uses its own values (see src/pir).
struct BfvParams {
  // Polynomial degree N. OpenPanther supports 2048 and 4096.
  std::size_t poly_degree = 2048;
  // t = 2^plain_bits. Kept within [2, 32] because shares are uint32 values.
  // Ignored when plain_modulus is set.
  std::size_t plain_bits = 24;
  // Bit sizes of the ciphertext modulus primes, as for
  // seal::CoeffModulus::Create. Empty: SEAL's BFVDefault for N.
  std::vector<int> coeff_modulus_bits = {};
  // Explicit t, for a t that is not a power of two (PIR's second layer uses
  // a prime). 0: t = 2^plain_bits. Must be in [2, 2^32].
  std::uint64_t plain_modulus = 0;
};

// The plaintext modulus t that `params` describes.
[[nodiscard]] inline std::uint64_t PlainModulus(const BfvParams& params) {
  return params.plain_modulus != 0 ? params.plain_modulus
                                   : std::uint64_t{1} << params.plain_bits;
}

// round(x * t / q) mod t, for x in [0, q): maps a value mod q to the nearest
// value mod t. H2A uses it to turn a ciphertext mask into a plaintext share.
[[nodiscard]] inline std::uint64_t ScaleRound(std::uint64_t x, std::uint64_t t,
                                              std::uint64_t q) {
  const unsigned __int128 num =
      static_cast<unsigned __int128>(x) * t + (q >> 1);
  return static_cast<std::uint64_t>(num / q) % t;
}

// The SEAL context for `params`, at 128-bit security. Client and server build
// it from the same parameters, so their contexts match. Throws
// std::invalid_argument if poly_degree is not 2048 or 4096, t is out of
// range (plain_bits outside [2, 32], or plain_modulus outside [2, 2^32]), or
// SEAL rejects the parameters.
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
[[nodiscard]] seal::GaloisKeys LoadGaloisKeys(
    const seal::SEALContext& context, std::span<const std::uint8_t> bytes);

}  // namespace caracal::utils
