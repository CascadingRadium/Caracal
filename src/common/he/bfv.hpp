#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "seal/seal.h"

namespace caracal::common::he {

struct BfvParams {
  std::size_t poly_degree = 2048;
  std::size_t plain_bits = 29;
  std::vector<int> coeff_modulus_bits = {};
  std::uint64_t plain_modulus = 0;
};

[[nodiscard]] inline std::uint64_t PlainModulus(const BfvParams& params) {
  return params.plain_modulus != 0 ? params.plain_modulus
                                   : std::uint64_t{1} << params.plain_bits;
}

[[nodiscard]] inline std::uint64_t ScaleRound(std::uint64_t x, std::uint64_t t,
                                              std::uint64_t q) {
  const unsigned __int128 num =
      static_cast<unsigned __int128>(x) * t + (q >> 1);
  return static_cast<std::uint64_t>(num / q) % t;
}

[[nodiscard]] seal::SEALContext MakeBfvContext(const BfvParams& params);

template <typename SealObject>
[[nodiscard]] std::vector<std::uint8_t> SaveSeal(const SealObject& object) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(object.save_size()));
  const auto written = object.save(
      reinterpret_cast<seal::seal_byte*>(bytes.data()), bytes.size());
  bytes.resize(static_cast<std::size_t>(written));
  return bytes;
}

[[nodiscard]] seal::Ciphertext LoadCiphertext(
    const seal::SEALContext& context, std::span<const std::uint8_t> bytes);
[[nodiscard]] seal::PublicKey LoadPublicKey(
    const seal::SEALContext& context, std::span<const std::uint8_t> bytes);
[[nodiscard]] seal::GaloisKeys LoadGaloisKeys(
    const seal::SEALContext& context, std::span<const std::uint8_t> bytes);

}  // namespace caracal::common::he
