#include "src/server/pir_server.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "seal/util/polyarithsmallmod.h"

namespace caracal::server {

namespace {

using common::pir::CheckLayer;
using common::pir::EncodedSelector;
using common::pir::GaloisElements;
using common::pir::GridShape;
using common::pir::kPirPlainModulus;
using common::pir::kPirPolyDegree;
using common::pir::LogCeil;
using common::pir::NumSlices;
using common::pir::PirParams;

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

// sum_i cts[i] * pts[i] over the non-null pts, each one slice of the PIR
// database (N * L words in NTT form), out of NTT form. The same arithmetic as
// Evaluator::multiply_plain + add_inplace (dyadic_product_coeffmod, then
// add_poly_coeffmod), straight from the database's words, so they are never
// copied into a seal::Plaintext. Nothing to sum, or only zero slices (a
// transparent sum), gives a fresh encryption of zero.
seal::Ciphertext DotProductWords(std::span<const seal::Ciphertext> cts,
                                 std::span<const std::uint64_t* const> pts,
                                 const seal::Evaluator& evaluator,
                                 const HeServer& he) {
  const std::vector<seal::Modulus>& moduli =
      he.context()
          .get_context_data(cts.front().parms_id())
          ->parms()
          .coeff_modulus();
  const std::size_t n = kPirPolyDegree;
  // destination = ct * pt, coefficient-wise per polynomial and prime.
  const auto multiply = [&](const seal::Ciphertext& ct, const std::uint64_t* pt,
                            seal::Ciphertext& destination) {
    for (std::size_t k = 0; k < ct.size(); ++k) {
      for (std::size_t l = 0; l < moduli.size(); ++l) {
        seal::util::dyadic_product_coeffmod(ct.data(k) + l * n, pt + l * n, n,
                                            moduli[l],
                                            destination.data(k) + l * n);
      }
    }
  };
  seal::Ciphertext acc;
  seal::Ciphertext term;
  bool have = false;
  for (std::size_t i = 0; i < cts.size(); ++i) {
    if (pts[i] == nullptr) {
      continue;
    }
    if (!have) {
      acc = cts[i];
      multiply(acc, pts[i], acc);
      have = true;
      continue;
    }
    if (term.size() == 0) {
      term = cts[i];  // allocated once, overwritten by every product
    }
    multiply(cts[i], pts[i], term);
    for (std::size_t k = 0; k < acc.size(); ++k) {
      for (std::size_t l = 0; l < moduli.size(); ++l) {
        seal::util::add_poly_coeffmod(acc.data(k) + l * n, term.data(k) + l * n,
                                      n, moduli[l], acc.data(k) + l * n);
      }
    }
  }
  if (!have || acc.is_transparent()) {
    return he.EncryptZero(he.context().first_parms_id());
  }
  evaluator.transform_from_ntt_inplace(acc);
  return acc;
}

// sum_i cts[i] * pts[i] over the pairs whose plaintext is non-zero, out of
// NTT form. All-zero plaintexts give a fresh encryption of zero.
seal::Ciphertext DotProduct(std::span<const seal::Ciphertext> cts,
                            std::span<const seal::Plaintext* const> pts,
                            const seal::Evaluator& evaluator,
                            const HeServer& he) {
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

}  // namespace

// ---- PirServer

PirServer::PirServer(PirParams params, const HeServer& layer0,
                     const HeServer& layer1,
                     std::span<const std::uint8_t> galois_layer0,
                     std::span<const std::uint8_t> galois_layer1)
    : params_(params),
      grid_(GridShape(params)),
      he_{&layer0, &layer1},
      galois_{common::he::LoadGaloisKeys(layer0.context(), galois_layer0),
              common::he::LoadGaloisKeys(layer1.context(), galois_layer1)},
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
                          const index::PirDatabase& db,
                          std::span<const std::uint32_t> cells,
                          const index::PirDatabase* padding) const {
  const std::size_t n0 = grid_[0];
  const std::size_t n1 = grid_[1];
  const std::size_t num = params_.num_elements;
  const std::size_t len = params_.element_coeffs;
  if (selector.layers[0].size() != n0 || selector.layers[1].size() != n1) {
    throw std::invalid_argument("PirServer::Respond: selector size mismatch");
  }
  // Words of one layer-0 plaintext slice, as the elements must be encoded.
  const std::size_t slice_words =
      kPirPolyDegree *
      he_[0]->context().first_context_data()->parms().coeff_modulus().size();
  const auto fits = [&](const index::PirDatabase& d) {
    return d.params().element_coeffs == len && d.slice_words() == slice_words;
  };
  if (!fits(db) || (padding != nullptr &&
                    (!fits(*padding) || padding->params().num_elements == 0))) {
    throw std::invalid_argument("PirServer::Respond: database mismatch");
  }
  if (cells.size() != num) {
    throw std::invalid_argument("PirServer::Respond: cells size mismatch");
  }
  std::vector<bool> seen(db.params().num_elements, false);
  for (const std::uint32_t e : cells) {
    if (e == kEmptyCell) {
      continue;
    }
    if (e == kPaddingCell) {
      if (padding == nullptr) {
        throw std::invalid_argument(
            "PirServer::Respond: a padding cell without a padding element");
      }
      continue;
    }
    if (e >= seen.size() || seen[e]) {
      throw std::invalid_argument(
          "PirServer::Respond: a cell is out of range or repeats an element");
    }
    seen[e] = true;
  }

  const HeServer& he0 = *he_[0];
  const HeServer& he1 = *he_[1];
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
  std::vector<const std::uint64_t*> column(n0);
  std::vector<seal::Plaintext> split(2 * n1);  // [2k + poly]
  std::vector<const seal::Plaintext*> split_ptrs(n1);

  for (std::size_t s = 0; s < slices; ++s) {
    // Layer 0: for each grid column k, sum_j Enc(row_j) * cell(j, k), so
    // only the selected row survives.
    for (std::size_t k = 0; k < n1; ++k) {
      for (std::size_t j = 0; j < n0; ++j) {
        const std::size_t cell = j * n1 + k;
        const std::uint32_t e = cell < num ? cells[cell] : kEmptyCell;
        column[j] = e == kEmptyCell     ? nullptr
                    : e == kPaddingCell ? padding->slice(0, s).data()
                                        : db.slice(e, s).data();
      }
      seal::Ciphertext ct = DotProductWords(rows, column, eval0, he0);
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
      const std::uint64_t mask_p = common::he::ScaleRound(b[i], p, q1);
      if (i < count) {
        out.server_shares[first + i] = static_cast<std::uint32_t>(
            common::he::ScaleRound(mask_p, kPirPlainModulus, p));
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
        common::he::LoadCiphertext(he_[layer]->context(), bytes[layer]);
  }
  return out;
}

}  // namespace caracal::server
