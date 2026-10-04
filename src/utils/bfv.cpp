// SPDX-License-Identifier: Apache-2.0
// Parameters follow OpenPanther's DisClient/DisServer (experimental/panther/
// protocol/dist_cmp.cc); this file is written independently, not adapted.
#include "src/utils/bfv.hpp"

#include <exception>
#include <stdexcept>
#include <string>

namespace caracal::utils {

seal::SEALContext MakeBfvContext(const BfvParams& params) {
  if (params.poly_degree != 2048 && params.poly_degree != 4096) {
    throw std::invalid_argument("BFV: poly_degree must be 2048 or 4096");
  }
  if (params.plain_modulus == 0 &&
      (params.plain_bits < 2 || params.plain_bits > 32)) {
    throw std::invalid_argument("BFV: plain_bits must be in [2, 32]");
  }
  constexpr std::uint64_t kMaxPlainModulus = std::uint64_t{1} << 32;
  if (params.plain_modulus != 0 &&
      (params.plain_modulus < 2 || params.plain_modulus > kMaxPlainModulus)) {
    throw std::invalid_argument("BFV: plain_modulus must be in [2, 2^32]");
  }

  seal::EncryptionParameters parms(seal::scheme_type::bfv);
  parms.set_poly_modulus_degree(params.poly_degree);
  try {
    parms.set_coeff_modulus(
        params.coeff_modulus_bits.empty()
            ? seal::CoeffModulus::BFVDefault(params.poly_degree)
            : seal::CoeffModulus::Create(params.poly_degree,
                                         params.coeff_modulus_bits));
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string("BFV: bad coeff_modulus_bits: ") +
                                e.what());
  }
  parms.set_plain_modulus(PlainModulus(params));

  // Default security level: 128-bit (HomomorphicEncryption.org standard).
  seal::SEALContext context(parms);
  if (!context.parameters_set()) {
    throw std::invalid_argument(std::string("BFV: SEAL rejected the ") +
                                "parameters: " +
                                context.parameter_error_message());
  }
  return context;
}

namespace {

template <typename SealObject>
SealObject Load(const seal::SEALContext& context,
                std::span<const std::uint8_t> bytes, const char* what) {
  SealObject object;
  try {
    object.load(context, reinterpret_cast<const seal::seal_byte*>(bytes.data()),
                bytes.size());
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string("BFV: invalid ") + what + ": " +
                                e.what());
  }
  return object;
}

}  // namespace

seal::Ciphertext LoadCiphertext(const seal::SEALContext& context,
                                std::span<const std::uint8_t> bytes) {
  return Load<seal::Ciphertext>(context, bytes, "ciphertext");
}

seal::PublicKey LoadPublicKey(const seal::SEALContext& context,
                              std::span<const std::uint8_t> bytes) {
  return Load<seal::PublicKey>(context, bytes, "public key");
}

seal::GaloisKeys LoadGaloisKeys(const seal::SEALContext& context,
                                std::span<const std::uint8_t> bytes) {
  return Load<seal::GaloisKeys>(context, bytes, "Galois keys");
}

}  // namespace caracal::utils
