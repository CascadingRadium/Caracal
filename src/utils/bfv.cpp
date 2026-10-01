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
  if (params.plain_bits < 2 || params.plain_bits > 32) {
    throw std::invalid_argument("BFV: plain_bits must be in [2, 32]");
  }

  seal::EncryptionParameters parms(seal::scheme_type::bfv);
  parms.set_poly_modulus_degree(params.poly_degree);
  parms.set_coeff_modulus(seal::CoeffModulus::BFVDefault(params.poly_degree));
  parms.set_plain_modulus(std::uint64_t{1} << params.plain_bits);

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

}  // namespace caracal::utils
