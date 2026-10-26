#include "src/server/pir/pir.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "seal/util/polyarithsmallmod.h"
#include "seal/util/uintarithsmallmod.h"

namespace caracal::server::pir {

using server::he::HeServer;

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

using Uint128 = unsigned __int128;

template <typename Acc>
std::size_t TermsBeforeFold(std::uint64_t q) {
  const Uint128 max = std::numeric_limits<Acc>::max();
  const Uint128 square = Uint128{q - 1} * (q - 1);
  return static_cast<std::size_t>(
      std::min<Uint128>((max - (q - 1)) / square, Uint128{SIZE_MAX}));
}

std::uint64_t Reduce(std::uint64_t value, const seal::Modulus& modulus) {
  return seal::util::barrett_reduce_64(value, modulus);
}

std::uint64_t Reduce(Uint128 value, const seal::Modulus& modulus) {
  const std::uint64_t words[2] = {static_cast<std::uint64_t>(value),
                                  static_cast<std::uint64_t>(value >> 64)};
  return seal::util::barrett_reduce_128(words, modulus);
}

template <typename Acc>
void MultiplyAccumulate(std::span<const std::uint64_t* const> lhs,
                        std::span<const std::uint64_t* const> rhs,
                        const seal::Modulus& modulus, std::span<Acc> acc,
                        std::uint64_t* out) {
  const std::size_t n = acc.size();
  const std::size_t fold = TermsBeforeFold<Acc>(modulus.value());
  std::fill(acc.begin(), acc.end(), Acc{0});
  std::size_t pending = 0;
  for (std::size_t t = 0; t < lhs.size(); ++t) {
    if (pending == fold) {
      for (std::size_t i = 0; i < n; ++i) {
        acc[i] = Reduce(acc[i], modulus);
      }
      pending = 0;
    }
    const std::uint64_t* a = lhs[t];
    const std::uint64_t* b = rhs[t];
    if constexpr (std::is_same_v<Acc, std::uint64_t>) {
      for (std::size_t i = 0; i < n; ++i) {
        acc[i] += static_cast<std::uint64_t>(static_cast<std::uint32_t>(a[i])) *
                  static_cast<std::uint32_t>(b[i]);
      }
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        acc[i] += static_cast<Uint128>(a[i]) * b[i];
      }
    }
    ++pending;
  }
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = Reduce(acc[i], modulus);
  }
}

seal::Ciphertext DotProductWords(std::span<const seal::Ciphertext> cts,
                                 std::span<const std::uint64_t* const> pts,
                                 const seal::Evaluator& evaluator,
                                 const HeServer& he) {
  const seal::parms_id_type parms_id = cts.front().parms_id();
  const std::vector<seal::Modulus>& moduli =
      he.context().get_context_data(parms_id)->parms().coeff_modulus();
  const std::size_t n = kPirPolyDegree;
  std::vector<std::size_t> terms;
  terms.reserve(cts.size());
  for (std::size_t i = 0; i < cts.size(); ++i) {
    if (pts[i] != nullptr) {
      terms.push_back(i);
    }
  }
  if (terms.empty()) {
    return he.EncryptZero(he.context().first_parms_id());
  }
  const std::size_t polys = cts[terms.front()].size();
  seal::Ciphertext acc(he.context(), parms_id);
  acc.resize(he.context(), parms_id, polys);
  acc.is_ntt_form() = true;
  std::vector<const std::uint64_t*> lhs(terms.size());
  std::vector<const std::uint64_t*> rhs(terms.size());
  std::vector<std::uint64_t> narrow(n);
  std::vector<Uint128> wide(n);
  for (std::size_t k = 0; k < polys; ++k) {
    for (std::size_t l = 0; l < moduli.size(); ++l) {
      for (std::size_t t = 0; t < terms.size(); ++t) {
        lhs[t] = cts[terms[t]].data(k) + l * n;
        rhs[t] = pts[terms[t]] + l * n;
      }
      std::uint64_t* out = acc.data(k) + l * n;
      if (moduli[l].bit_count() <= 32) {
        MultiplyAccumulate<std::uint64_t>(lhs, rhs, moduli[l], narrow, out);
      } else {
        MultiplyAccumulate<Uint128>(lhs, rhs, moduli[l], wide, out);
      }
    }
  }
  if (acc.is_transparent()) {
    return he.EncryptZero(he.context().first_parms_id());
  }
  evaluator.transform_from_ntt_inplace(acc);
  return acc;
}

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

std::vector<seal::Ciphertext> PirServer::Expand(const seal::Ciphertext& packed,
                                                std::size_t count,
                                                std::size_t layer) const {
  const seal::Evaluator& evaluator = evaluator_[layer];
  const seal::GaloisKeys& keys = galois_[layer];
  const seal::SEALContext& context = he_[layer]->context();
  const std::size_t two_n = 2 * kPirPolyDegree;
  const std::size_t logm = LogCeil(count);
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
  std::vector<seal::Plaintext> split(2 * n1);
  std::vector<const seal::Plaintext*> split_ptrs(n1);

  for (std::size_t s = 0; s < slices; ++s) {
    for (std::size_t k = 0; k < n1; ++k) {
      for (std::size_t j = 0; j < n0; ++j) {
        const std::size_t cell = j * n1 + k;
        const std::uint32_t e = cell < num ? cells[cell] : kEmptyCell;
        column[j] = e == kEmptyCell     ? nullptr
                    : e == kPaddingCell ? padding->slice(0, s).data()
                                        : db.slice(e, s).data();
      }
      seal::Ciphertext ct = DotProductWords(rows, column, eval0, he0);
      eval0.mod_switch_to_inplace(ct, context0.last_parms_id());
      eval0.add_inplace(ct, he0.EncryptZero(context0.last_parms_id()));
      split[2 * k] = PolyToPlaintext(ct, 0, eval1, context1);
      split[2 * k + 1] = PolyToPlaintext(ct, 1, eval1, context1);
    }

    std::array<seal::Ciphertext, 2> reply;
    for (std::size_t poly = 0; poly < 2; ++poly) {
      for (std::size_t k = 0; k < n1; ++k) {
        split_ptrs[k] = &split[2 * k + poly];
      }
      reply[poly] = DotProduct(cols, split_ptrs, eval1, he1);
      eval1.mod_switch_to_inplace(reply[poly], context1.last_parms_id());
      eval1.add_inplace(reply[poly], he1.EncryptZero(context1.last_parms_id()));
    }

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

}  // namespace caracal::server::pir
