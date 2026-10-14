#include "src/client/pir_client.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "seal/util/polyarithsmallmod.h"
#include "seal/util/uintarithsmallmod.h"

namespace caracal::client {

namespace {

using common::pir::kPirPolyDegree;

// Multiplies every coefficient of `ct` by 2^-log2 mod each prime.
void MultiplyByInversePowerOfTwo(seal::Ciphertext& ct,
                                 const seal::SEALContext& context,
                                 std::size_t log2) {
  const auto& moduli =
      context.get_context_data(ct.parms_id())->parms().coeff_modulus();
  const std::size_t n = ct.poly_modulus_degree();
  for (std::size_t l = 0; l < moduli.size(); ++l) {
    std::uint64_t inverse = 0;
    if (!seal::util::try_invert_uint_mod(std::uint64_t{1} << log2, moduli[l],
                                         inverse)) {
      throw std::logic_error("PIR: 2^l has no inverse mod q");
    }
    for (std::size_t k = 0; k < ct.size(); ++k) {
      std::uint64_t* poly = ct.data(k) + l * n;
      seal::util::multiply_poly_scalar_coeffmod(poly, n, inverse, moduli[l],
                                                poly);
    }
  }
}

}  // namespace

PirClient::PirClient(common::pir::PirParams params, HeClient& layer0,
                     HeClient& layer1)
    : params_(params),
      grid_(common::pir::GridShape(params)),
      he_{&layer0, &layer1} {
  common::pir::CheckLayer(layer0.context(), 0, "PirClient");
  common::pir::CheckLayer(layer1.context(), 1, "PirClient");
}

std::array<std::vector<std::uint8_t>, 2> PirClient::GaloisKeysBytes() {
  return {he_[0]->GaloisKeysBytes(common::pir::GaloisElements(grid_[0])),
          he_[1]->GaloisKeysBytes(common::pir::GaloisElements(grid_[1]))};
}

common::pir::EncodedSelector PirClient::EncodeSelector(
    std::size_t index) const {
  if (index >= params_.num_elements) {
    throw std::out_of_range("PirClient::EncodeSelector: index out of range");
  }
  // OpenPanther's ComputeIndices for d = 2.
  const std::array<std::size_t, 2> position = {index / grid_[1],
                                               index % grid_[1]};
  common::pir::EncodedSelector out;
  for (std::size_t layer = 0; layer < 2; ++layer) {
    std::vector<std::uint64_t> coeffs(position[layer] + 1, 0);
    coeffs[position[layer]] = 1;
    seal::Ciphertext ct = he_[layer]->Encrypt(coeffs);
    MultiplyByInversePowerOfTwo(ct, he_[layer]->context(),
                                common::pir::LogCeil(grid_[layer]));
    out.layers[layer] = std::move(ct);
  }
  return out;
}

std::vector<std::uint32_t> PirClient::DecodeReply(
    const common::pir::Reply& reply) {
  const std::size_t slices = common::pir::NumSlices(params_);
  if (reply.ciphertexts.size() != 2 * slices) {
    throw std::invalid_argument(
        "PirClient::DecodeReply: expected two ciphertexts per slice");
  }
  const seal::SEALContext& context0 = he_[0]->context();
  const seal::parms_id_type last0 = context0.last_parms_id();
  const std::size_t n = kPirPolyDegree;
  const std::size_t len = params_.element_coeffs;

  std::vector<std::uint32_t> share(len);
  for (std::size_t s = 0; s < slices; ++s) {
    // Layer 1 decrypts to the two polynomials of a layer-0 ciphertext at its
    // last level (the first one masked by the server).
    seal::Ciphertext inner(context0, last0);
    inner.resize(context0, last0, 2);
    for (std::size_t poly = 0; poly < 2; ++poly) {
      const std::vector<std::uint64_t> coeffs =
          he_[1]->Decrypt(reply.ciphertexts[2 * s + poly]);
      std::copy_n(coeffs.begin(), n, inner.data(poly));
    }
    const std::vector<std::uint64_t> values = he_[0]->Decrypt(inner);
    const std::size_t first = s * n;
    const std::size_t count = std::min(n, len - first);
    for (std::size_t i = 0; i < count; ++i) {
      share[first + i] = static_cast<std::uint32_t>(values[i]);
    }
  }
  return share;
}

common::pir::Reply PirClient::LoadReply(
    std::span<const std::vector<std::uint8_t>> bytes) const {
  common::pir::Reply reply;
  reply.ciphertexts.reserve(bytes.size());
  for (const auto& b : bytes) {
    reply.ciphertexts.push_back(
        common::he::LoadCiphertext(he_[1]->context(), b));
  }
  return reply;
}

}  // namespace caracal::client
