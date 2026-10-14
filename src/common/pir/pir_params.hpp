#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "seal/seal.h"
#include "src/common/he/bfv.hpp"

namespace caracal::common::pir {

inline constexpr std::size_t kPirPolyDegree = 4096;
inline constexpr std::size_t kPirPlainBits = 12;
inline constexpr std::uint64_t kPirPlainModulus = std::uint64_t{1}
                                                  << kPirPlainBits;
inline constexpr std::array<int, 3> kPirLayer0ModulusBits = {24, 36, 37};
inline constexpr std::array<int, 3> kPirLayer1ModulusBits = {36, 36, 37};

struct PirParams {
  std::size_t num_elements = 0;
  std::size_t element_coeffs = 0;
};

[[nodiscard]] std::array<he::BfvParams, 2> PirHeParams();

[[nodiscard]] std::array<std::size_t, 2> GridShape(const PirParams& params);

[[nodiscard]] std::size_t NumSlices(const PirParams& params);

[[nodiscard]] std::size_t LogCeil(std::size_t m);

[[nodiscard]] std::vector<std::uint32_t> GaloisElements(std::size_t m);

void CheckLayer(const seal::SEALContext& context, std::size_t layer,
                const char* who);

struct EncodedSelector {
  std::array<seal::Ciphertext, 2> layers;
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> ToBytes() const;
};

struct Reply {
  std::vector<seal::Ciphertext> ciphertexts;
  [[nodiscard]] std::vector<std::vector<std::uint8_t>> ToBytes() const;
};

}  // namespace caracal::common::pir
