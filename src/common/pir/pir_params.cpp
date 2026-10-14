#include "src/common/pir/pir_params.hpp"

#include <algorithm>
#include <bit>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace caracal::common::pir {

namespace {

std::vector<std::vector<std::uint8_t>> SaveAll(
    std::span<const seal::Ciphertext> cts) {
  std::vector<std::vector<std::uint8_t>> out;
  out.reserve(cts.size());
  for (const seal::Ciphertext& ct : cts) {
    out.push_back(he::SaveSeal(ct));
  }
  return out;
}

}  // namespace

std::array<he::BfvParams, 2> PirHeParams() {
  // OpenPanther's SealPir::SetPolyModulusDegree.
  he::BfvParams layer0{.poly_degree = kPirPolyDegree,
                       .plain_bits = kPirPlainBits,
                       .coeff_modulus_bits = {kPirLayer0ModulusBits.begin(),
                                              kPirLayer0ModulusBits.end()}};
  // SEAL drops primes from the end when mod-switching, so a layer-0
  // ciphertext at its last level lives mod the first (24-bit) prime p.
  const std::uint64_t p =
      seal::CoeffModulus::Create(kPirPolyDegree, layer0.coeff_modulus_bits)
          .front()
          .value();
  he::BfvParams layer1{.poly_degree = kPirPolyDegree,
                       .coeff_modulus_bits = {kPirLayer1ModulusBits.begin(),
                                              kPirLayer1ModulusBits.end()},
                       .plain_modulus = p};
  return {std::move(layer0), std::move(layer1)};
}

std::array<std::size_t, 2> GridShape(const PirParams& params) {
  if (params.num_elements == 0 || params.element_coeffs == 0) {
    throw std::invalid_argument(
        "PIR: num_elements and element_coeffs must be > 0");
  }
  // OpenPanther's GetDimensions with d = 2: start from floor(sqrt(n)) (at
  // least 2) in both dimensions and grow one at a time until the grid holds
  // n elements.
  std::size_t root = 1;
  while ((root + 1) * (root + 1) <= params.num_elements) {
    ++root;
  }
  std::array<std::size_t, 2> grid = {std::max<std::size_t>(root, 2),
                                     std::max<std::size_t>(root, 2)};
  for (std::size_t i = 0; i < 2 && grid[0] * grid[1] < params.num_elements;
       ++i) {
    ++grid[i];
  }
  // Expansion makes up to N ciphertexts from one; OpenPanther also needs
  // n_i % N != 0.
  if (grid[0] >= kPirPolyDegree || grid[1] >= kPirPolyDegree) {
    throw std::invalid_argument("PIR: too many elements for one query");
  }
  return grid;
}

std::size_t NumSlices(const PirParams& params) {
  return (params.element_coeffs + kPirPolyDegree - 1) / kPirPolyDegree;
}

std::size_t LogCeil(std::size_t m) { return std::bit_width(m - 1); }

std::vector<std::uint32_t> GaloisElements(std::size_t m) {
  std::vector<std::uint32_t> elts;
  for (std::size_t i = 0; i < LogCeil(m); ++i) {
    elts.push_back(static_cast<std::uint32_t>(
        (kPirPolyDegree + (std::size_t{1} << i)) >> i));
  }
  return elts;
}

void CheckLayer(const seal::SEALContext& context, std::size_t layer,
                const char* who) {
  const seal::SEALContext expected = he::MakeBfvContext(PirHeParams()[layer]);
  if (context.key_parms_id() != expected.key_parms_id()) {
    throw std::invalid_argument(std::string(who) + ": HE block of layer " +
                                std::to_string(layer) +
                                " was not built from PirHeParams()");
  }
}

std::vector<std::vector<std::uint8_t>> EncodedSelector::ToBytes() const {
  return SaveAll(layers);
}

std::vector<std::vector<std::uint8_t>> Reply::ToBytes() const {
  return SaveAll(ciphertexts);
}

}  // namespace caracal::common::pir
