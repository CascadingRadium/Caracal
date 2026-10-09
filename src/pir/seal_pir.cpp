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
// customized SealPIR (experimental/panther/protocol/customize_pir/
// seal_pir.cc): GetDimensions, ComputeIndices, ExpandQuery,
// multiply_power_of_X, GenerateQuery's 2^-l scaling, GenerateReplyCustomed
// and H2A. Changes: split into PirDatabase / PirClient / PirServer over
// Caracal's HE block (keys and encryption live in utils::HeClient /
// HeServer), one element per plaintext slice with elements spanning several
// slices, the per-query shuffle passed as an `order` map, single-threaded,
// and the second reply ciphertext is re-randomized too.
#include "src/pir/seal_pir.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>
#include <utility>

#include "seal/util/polyarithsmallmod.h"
#include "seal/util/uintarithsmallmod.h"

namespace caracal::pir {

namespace {

constexpr std::uint64_t kPlainModulus0 = std::uint64_t{1} << kPirPlainBits;

// ceil(log2(m)) for m >= 1.
std::size_t LogCeil(std::size_t m) { return std::bit_width(m - 1); }

// Galois elements (N + 2^i) / 2^i, i < ceil(log2(m)): what expanding a
// selector into m ciphertexts needs.
std::vector<std::uint32_t> GaloisElements(std::size_t m) {
  std::vector<std::uint32_t> elts;
  for (std::size_t i = 0; i < LogCeil(m); ++i) {
    elts.push_back(static_cast<std::uint32_t>(
        (kPirPolyDegree + (std::size_t{1} << i)) >> i));
  }
  return elts;
}

// Throws unless `context` was built from PirHeParams()[layer].
void CheckLayer(const seal::SEALContext& context, std::size_t layer,
                const char* who) {
  const seal::SEALContext expected =
      utils::MakeBfvContext(PirHeParams()[layer]);
  if (context.key_parms_id() != expected.key_parms_id()) {
    throw std::invalid_argument(std::string(who) + ": HE block of layer " +
                                std::to_string(layer) +
                                " was not built from PirHeParams()");
  }
}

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

// destination = ct * x^shift (negacyclic, so x^N = -1).
void MultiplyPowerOfX(const seal::Ciphertext& ct, std::size_t shift,
                      const seal::SEALContext& context,
                      seal::Ciphertext& destination) {
  const auto& moduli =
      context.get_context_data(ct.parms_id())->parms().coeff_modulus();
  const std::size_t n = ct.poly_modulus_degree();
  destination = ct;
  for (std::size_t k = 0; k < ct.size(); ++k) {
    for (std::size_t l = 0; l < moduli.size(); ++l) {
      seal::util::negacyclic_shift_poly_coeffmod(
          ct.data(k) + l * n, n, shift, moduli[l], destination.data(k) + l * n);
    }
  }
}

// One polynomial of a single-prime ciphertext as a plaintext of the next
// layer (whose t is that prime), in NTT form unless it is zero.
seal::Plaintext PolyToPlaintext(const seal::Ciphertext& ct, std::size_t poly,
                                const seal::Evaluator& evaluator,
                                const seal::SEALContext& next) {
  const std::size_t n = ct.poly_modulus_degree();
  seal::Plaintext pt(n);
  std::copy_n(ct.data(poly), n, pt.data());
  if (!pt.is_zero()) {
    evaluator.transform_to_ntt_inplace(pt, next.first_parms_id());
  }
  return pt;
}

// sum_i cts[i] * pts[i] over the pairs whose plaintext is non-zero, out of
// NTT form. All-zero plaintexts give a fresh encryption of zero.
seal::Ciphertext DotProduct(std::span<const seal::Ciphertext> cts,
                            std::span<const seal::Plaintext* const> pts,
                            const seal::Evaluator& evaluator,
                            const utils::HeServer& he) {
  seal::Ciphertext acc;
  seal::Ciphertext term;
  bool have = false;
  for (std::size_t i = 0; i < cts.size(); ++i) {
    if (pts[i] == nullptr || pts[i]->is_zero()) {
      continue;
    }
    if (!have) {
      evaluator.multiply_plain(cts[i], *pts[i], acc);
      have = true;
    } else {
      evaluator.multiply_plain(cts[i], *pts[i], term);
      evaluator.add_inplace(acc, term);
    }
  }
  if (!have) {
    return he.EncryptZero(he.context().first_parms_id());
  }
  evaluator.transform_from_ntt_inplace(acc);
  return acc;
}

std::vector<std::vector<std::uint8_t>> SaveAll(
    std::span<const seal::Ciphertext> cts) {
  std::vector<std::vector<std::uint8_t>> out;
  out.reserve(cts.size());
  for (const seal::Ciphertext& ct : cts) {
    out.push_back(utils::SaveSeal(ct));
  }
  return out;
}

}  // namespace

std::array<utils::BfvParams, 2> PirHeParams() {
  // OpenPanther's SealPir::SetPolyModulusDegree.
  utils::BfvParams layer0{.poly_degree = kPirPolyDegree,
                          .plain_bits = kPirPlainBits,
                          .coeff_modulus_bits = {24, 36, 37}};
  // SEAL drops primes from the end when mod-switching, so a layer-0
  // ciphertext at its last level lives mod the first (24-bit) prime p.
  const std::uint64_t p =
      seal::CoeffModulus::Create(kPirPolyDegree, layer0.coeff_modulus_bits)
          .front()
          .value();
  utils::BfvParams layer1{.poly_degree = kPirPolyDegree,
                          .coeff_modulus_bits = {36, 36, 37},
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

std::vector<std::vector<std::uint8_t>> EncodedSelector::ToBytes() const {
  return SaveAll(layers);
}

std::vector<std::vector<std::uint8_t>> Reply::ToBytes() const {
  return SaveAll(ciphertexts);
}

// ---- PirDatabase

PirDatabase::PirDatabase(PirParams params,
                         std::span<const std::uint32_t> elements)
    : params_(params), num_slices_(NumSlices(params)) {
  (void)GridShape(params);  // validates
  const std::size_t len = params.element_coeffs;
  if (elements.size() != params.num_elements * len) {
    throw std::invalid_argument(
        "PirDatabase: elements must be num_elements x element_coeffs");
  }
  const seal::SEALContext context = utils::MakeBfvContext(PirHeParams()[0]);
  const seal::Evaluator evaluator(context);
  const std::size_t n = kPirPolyDegree;

  plaintexts_.reserve(params.num_elements * num_slices_);
  for (std::size_t e = 0; e < params.num_elements; ++e) {
    for (std::size_t s = 0; s < num_slices_; ++s) {
      const std::size_t first = s * n;
      const std::size_t count = std::min(n, len - first);
      seal::Plaintext pt(n);  // unused tail stays 0
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t v = elements[e * len + first + i];
        if (v >= kPlainModulus0) {
          throw std::invalid_argument("PirDatabase: value >= 2^12");
        }
        pt[i] = v;
      }
      if (!pt.is_zero()) {
        evaluator.transform_to_ntt_inplace(pt, context.first_parms_id());
      }
      plaintexts_.push_back(std::move(pt));
    }
  }
}

// ---- PirClient

PirClient::PirClient(PirParams params, utils::HeClient& layer0,
                     utils::HeClient& layer1)
    : params_(params), grid_(GridShape(params)), he_{&layer0, &layer1} {
  CheckLayer(layer0.context(), 0, "PirClient");
  CheckLayer(layer1.context(), 1, "PirClient");
}

std::array<std::vector<std::uint8_t>, 2> PirClient::GaloisKeysBytes() {
  return {he_[0]->GaloisKeysBytes(GaloisElements(grid_[0])),
          he_[1]->GaloisKeysBytes(GaloisElements(grid_[1]))};
}

EncodedSelector PirClient::EncodeSelector(std::size_t index) const {
  if (index >= params_.num_elements) {
    throw std::out_of_range("PirClient::EncodeSelector: index out of range");
  }
  // OpenPanther's ComputeIndices for d = 2.
  const std::array<std::size_t, 2> position = {index / grid_[1],
                                               index % grid_[1]};
  EncodedSelector out;
  for (std::size_t layer = 0; layer < 2; ++layer) {
    std::vector<std::uint64_t> coeffs(position[layer] + 1, 0);
    coeffs[position[layer]] = 1;
    seal::Ciphertext ct = he_[layer]->Encrypt(coeffs);
    MultiplyByInversePowerOfTwo(ct, he_[layer]->context(),
                                LogCeil(grid_[layer]));
    out.layers[layer] = std::move(ct);
  }
  return out;
}

std::vector<std::uint32_t> PirClient::DecodeReply(const Reply& reply) {
  const std::size_t slices = NumSlices(params_);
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

Reply PirClient::LoadReply(
    std::span<const std::vector<std::uint8_t>> bytes) const {
  Reply reply;
  reply.ciphertexts.reserve(bytes.size());
  for (const auto& b : bytes) {
    reply.ciphertexts.push_back(utils::LoadCiphertext(he_[1]->context(), b));
  }
  return reply;
}

// ---- PirServer

PirServer::PirServer(PirParams params, const utils::HeServer& layer0,
                     const utils::HeServer& layer1,
                     std::span<const std::uint8_t> galois_layer0,
                     std::span<const std::uint8_t> galois_layer1)
    : params_(params),
      grid_(GridShape(params)),
      he_{&layer0, &layer1},
      galois_{utils::LoadGaloisKeys(layer0.context(), galois_layer0),
              utils::LoadGaloisKeys(layer1.context(), galois_layer1)},
      evaluator_{seal::Evaluator(layer0.context()),
                 seal::Evaluator(layer1.context())} {
  CheckLayer(layer0.context(), 0, "PirServer");
  CheckLayer(layer1.context(), 1, "PirServer");
  for (std::size_t layer = 0; layer < 2; ++layer) {
    for (const std::uint32_t elt : GaloisElements(grid_[layer])) {
      if (!galois_[layer].has_key(elt)) {
        throw std::invalid_argument("PirServer: missing Galois key");
      }
    }
  }
}

ExpandedSelector PirServer::DecodeSelector(
    const EncodedSelector& selector) const {
  ExpandedSelector out;
  for (std::size_t layer = 0; layer < 2; ++layer) {
    const seal::Ciphertext& ct = selector.layers[layer];
    const seal::SEALContext& context = he_[layer]->context();
    if (!seal::is_valid_for(ct, context) ||
        ct.parms_id() != context.first_parms_id() || ct.size() != 2 ||
        ct.is_ntt_form()) {
      throw std::invalid_argument(
          "PirServer::DecodeSelector: not a fresh ciphertext of its layer");
    }
    out.layers[layer] = Expand(ct, grid_[layer], layer);
  }
  return out;
}

// SealPIR's oblivious expansion (OpenPanther's ExpandQuery). Round i splits
// every ciphertext c into c + Gal_i(c), which keeps the even-indexed
// coefficients (doubled), and (c + Gal_i(c)) * x^-2^i computed via the
// automorphism, which keeps the odd ones moved down. After ceil(log2 m)
// rounds, output j holds coefficient j of the input in its constant term,
// times 2^ceil(log2 m), which the client's 2^-l pre-scaling cancels.
std::vector<seal::Ciphertext> PirServer::Expand(const seal::Ciphertext& packed,
                                                std::size_t count,
                                                std::size_t layer) const {
  const seal::Evaluator& evaluator = evaluator_[layer];
  const seal::GaloisKeys& keys = galois_[layer];
  const seal::SEALContext& context = he_[layer]->context();
  const std::size_t two_n = 2 * kPirPolyDegree;
  const std::size_t logm = LogCeil(count);  // >= 1, as count >= 2
  const std::vector<std::uint32_t> elts = GaloisElements(count);
  const seal::Plaintext two("2");

  std::vector<seal::Ciphertext> temp(count);
  std::vector<seal::Ciphertext> next(count);
  temp[0] = packed;
  std::size_t filled = 1;
  seal::Ciphertext rotated;
  seal::Ciphertext shifted;
  seal::Ciphertext rotated_shifted;

  for (std::size_t i = 0; i + 1 < logm; ++i) {
    const std::size_t shift = two_n - (std::size_t{1} << i);
    const std::size_t rotated_shift = (shift * elts[i]) % two_n;
    for (std::size_t a = 0; a < filled; ++a) {
      evaluator.apply_galois(temp[a], elts[i], keys, rotated);
      evaluator.add(temp[a], rotated, next[a]);
      MultiplyPowerOfX(temp[a], shift, context, shifted);
      MultiplyPowerOfX(rotated, rotated_shift, context, rotated_shifted);
      evaluator.add(shifted, rotated_shifted, next[a + filled]);
    }
    temp.swap(next);
    filled <<= 1;
  }

  // Last round. Ciphertexts with no partner slot (count is not a power of
  // two) are doubled instead, so every output carries the same factor.
  const std::size_t shift = two_n - (std::size_t{1} << (logm - 1));
  const std::size_t rotated_shift = (shift * elts[logm - 1]) % two_n;
  for (std::size_t a = 0; a < filled; ++a) {
    if (a + filled >= count) {
      evaluator.multiply_plain(temp[a], two, next[a]);
      continue;
    }
    evaluator.apply_galois(temp[a], elts[logm - 1], keys, rotated);
    evaluator.add(temp[a], rotated, next[a]);
    MultiplyPowerOfX(temp[a], shift, context, shifted);
    MultiplyPowerOfX(rotated, rotated_shift, context, rotated_shifted);
    evaluator.add(shifted, rotated_shifted, next[a + filled]);
  }
  return next;
}

Answer PirServer::Respond(const ExpandedSelector& selector,
                          const PirDatabase& db,
                          std::span<const std::uint32_t> order) const {
  const std::size_t n0 = grid_[0];
  const std::size_t n1 = grid_[1];
  const std::size_t num = params_.num_elements;
  const std::size_t len = params_.element_coeffs;
  if (selector.layers[0].size() != n0 || selector.layers[1].size() != n1) {
    throw std::invalid_argument("PirServer::Respond: selector size mismatch");
  }
  if (db.params().num_elements != num || db.params().element_coeffs != len) {
    throw std::invalid_argument("PirServer::Respond: database mismatch");
  }
  if (order.size() != num) {
    throw std::invalid_argument("PirServer::Respond: order size mismatch");
  }
  std::vector<bool> seen(num, false);
  for (const std::uint32_t e : order) {
    if (e >= num || seen[e]) {
      throw std::invalid_argument(
          "PirServer::Respond: order is not a permutation");
    }
    seen[e] = true;
  }

  const utils::HeServer& he0 = *he_[0];
  const utils::HeServer& he1 = *he_[1];
  const seal::SEALContext& context0 = he0.context();
  const seal::SEALContext& context1 = he1.context();
  const seal::Evaluator& eval0 = evaluator_[0];
  const seal::Evaluator& eval1 = evaluator_[1];
  // p: layer 0's last prime and layer 1's t; q1: layer 1's last prime.
  const std::uint64_t p = he1.plain_modulus();
  const std::uint64_t q1 =
      context1.last_context_data()->parms().coeff_modulus().front().value();

  std::vector<seal::Ciphertext> rows = selector.layers[0];
  for (seal::Ciphertext& ct : rows) {
    eval0.transform_to_ntt_inplace(ct);
  }
  std::vector<seal::Ciphertext> cols = selector.layers[1];
  for (seal::Ciphertext& ct : cols) {
    eval1.transform_to_ntt_inplace(ct);
  }

  const std::size_t n = kPirPolyDegree;
  const std::size_t slices = NumSlices(params_);
  Answer out;
  out.server_shares.resize(len);
  out.for_client.ciphertexts.reserve(2 * slices);
  std::vector<const seal::Plaintext*> column(n0);
  std::vector<seal::Plaintext> split(2 * n1);  // [2k + poly]
  std::vector<const seal::Plaintext*> split_ptrs(n1);

  for (std::size_t s = 0; s < slices; ++s) {
    // Layer 0: for each grid column k, sum_j Enc(row_j) * cell(j, k), so
    // only the selected row survives.
    for (std::size_t k = 0; k < n1; ++k) {
      for (std::size_t j = 0; j < n0; ++j) {
        const std::size_t cell = j * n1 + k;
        column[j] = cell < num ? &db.plaintext(order[cell], s) : nullptr;
      }
      seal::Ciphertext ct = DotProduct(rows, column, eval0, he0);
      // Down to the single prime p, then re-randomize: the client sees this
      // ciphertext's polynomials, which must not expose the server's linear
      // combination.
      eval0.mod_switch_to_inplace(ct, context0.last_parms_id());
      eval0.add_inplace(ct, he0.EncryptZero(context0.last_parms_id()));
      // Its two polynomials (values mod p) are two layer-1 plaintexts.
      split[2 * k] = PolyToPlaintext(ct, 0, eval1, context1);
      split[2 * k + 1] = PolyToPlaintext(ct, 1, eval1, context1);
    }

    // Layer 1: for each polynomial, sum_k Enc(col_k) * split(k, poly), so
    // only the selected column survives.
    std::array<seal::Ciphertext, 2> reply;
    for (std::size_t poly = 0; poly < 2; ++poly) {
      for (std::size_t k = 0; k < n1; ++k) {
        split_ptrs[k] = &split[2 * k + poly];
      }
      reply[poly] = DotProduct(cols, split_ptrs, eval1, he1);
      eval1.mod_switch_to_inplace(reply[poly], context1.last_parms_id());
      // Fresh randomness hides the linear combination over the other
      // columns (reply[0] needs it anyway as the PIR2A mask).
      eval1.add_inplace(reply[poly], he1.EncryptZero(context1.last_parms_id()));
    }

    // PIR2A (OpenPanther's H2A). reply[0] = (b, a) encrypts c0 of the inner
    // ciphertext. Zeroing b makes the client decrypt c0 - round(p b / q1);
    // that shift carries through the inner decryption as
    // -round(2^12 / p * round(p b / q1)), which the server keeps as its
    // share. b is pseudorandom (fresh encryption of zero), so the client's
    // share is masked.
    std::uint64_t* b = reply[0].data(0);
    const std::size_t first = s * n;
    const std::size_t count = std::min(n, len - first);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t mask_p = utils::ScaleRound(b[i], p, q1);
      if (i < count) {
        out.server_shares[first + i] = static_cast<std::uint32_t>(
            utils::ScaleRound(mask_p, kPlainModulus0, p));
      }
      b[i] = 0;
    }
    out.for_client.ciphertexts.push_back(std::move(reply[0]));
    out.for_client.ciphertexts.push_back(std::move(reply[1]));
  }
  return out;
}

EncodedSelector PirServer::LoadSelector(
    std::span<const std::vector<std::uint8_t>> bytes) const {
  if (bytes.size() != 2) {
    throw std::invalid_argument(
        "PirServer::LoadSelector: expected one ciphertext per layer");
  }
  EncodedSelector out;
  for (std::size_t layer = 0; layer < 2; ++layer) {
    out.layers[layer] =
        utils::LoadCiphertext(he_[layer]->context(), bytes[layer]);
  }
  return out;
}

}  // namespace caracal::pir
