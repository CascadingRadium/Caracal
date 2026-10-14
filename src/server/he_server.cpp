// Follows OpenPanther's DisServer (experimental/panther/protocol/dist_cmp.cc)
// in method; written independently against SEAL's public API, not adapted.
#include "src/server/he_server.hpp"

#include <stdexcept>
#include <utility>

namespace caracal::server {

using common::he::BfvParams;
using common::he::LoadPublicKey;
using common::he::MakeBfvContext;
using common::he::ScaleRound;

HeServer::HeServer(BfvParams params,
                   std::span<const std::uint8_t> client_public_key)
    : params_(params),
      context_(MakeBfvContext(params)),
      public_key_(LoadPublicKey(context_, client_public_key)),
      encryptor_(context_, public_key_),
      evaluator_(context_) {}

seal::Ciphertext HeServer::EncryptZero(seal::parms_id_type parms_id) const {
  if (!context_.get_context_data(parms_id)) {
    throw std::invalid_argument("HeServer::EncryptZero: unknown parms_id");
  }
  seal::Ciphertext zero;
  encryptor_.encrypt_zero(parms_id, zero);
  return zero;
}

std::vector<seal::Ciphertext> HeServer::InnerProducts(
    std::span<const seal::Ciphertext> enc_query,
    std::span<const std::uint32_t> rows, std::size_t dims) const {
  if (dims == 0 || enc_query.size() != dims) {
    throw std::invalid_argument(
        "HeServer::InnerProducts: need one query ciphertext per dimension");
  }
  if (rows.empty() || rows.size() % dims != 0) {
    throw std::invalid_argument(
        "HeServer::InnerProducts: rows must be a non-empty multiple of dims");
  }
  const std::size_t n = poly_degree();
  const std::size_t num_rows = rows.size() / dims;
  const std::size_t num_cts = (num_rows + n - 1) / n;

  std::vector<seal::Ciphertext> out(num_cts);
  for (std::size_t c = 0; c < num_cts; ++c) {
    const std::size_t first = c * n;
    const std::size_t count = std::min(n, num_rows - first);
    bool have_sum = false;
    for (std::size_t j = 0; j < dims; ++j) {
      // g_j: coordinate j of rows first .. first+count-1, one per coefficient.
      seal::Plaintext g(n);
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t v = rows[(first + i) * dims + j];
        if (v >= plain_modulus()) {
          throw std::invalid_argument("HeServer::InnerProducts: value >= t");
        }
        g[i] = v;
      }
      // SEAL refuses to produce a "transparent" result from an all-zero
      // plaintext; such a term contributes nothing anyway.
      if (g.is_zero()) {
        continue;
      }
      seal::Ciphertext term;
      evaluator_.multiply_plain(enc_query[j], g, term);
      if (have_sum) {
        evaluator_.add_inplace(out[c], term);
      } else {
        out[c] = std::move(term);
        have_sum = true;
      }
    }
    if (!have_sum) {
      encryptor_.encrypt_zero(out[c]);  // every coordinate was zero
    }
  }
  return out;
}

std::vector<std::uint32_t> HeServer::H2A(std::vector<seal::Ciphertext>& cts,
                                         std::size_t count) const {
  const std::size_t n = poly_degree();
  if (count > cts.size() * n) {
    throw std::invalid_argument("HeServer::H2A: count exceeds coefficients");
  }
  const seal::parms_id_type last = context_.last_parms_id();
  const std::uint64_t q =
      context_.get_context_data(last)->parms().coeff_modulus().front().value();
  const std::uint64_t t = plain_modulus();

  std::vector<std::uint32_t> shares(count);
  for (std::size_t c = 0; c < cts.size(); ++c) {
    seal::Ciphertext& ct = cts[c];
    if (ct.is_ntt_form()) {
      evaluator_.transform_from_ntt_inplace(ct);
    }
    // Fresh randomness in both components, so b is a fresh pseudorandom mask.
    seal::Ciphertext zero;
    encryptor_.encrypt_zero(ct.parms_id(), zero);
    evaluator_.add_inplace(ct, zero);
    // One RNS prime left: b is then a plain polynomial mod q.
    evaluator_.mod_switch_to_inplace(ct, last);
    if (ct.size() != 2 || ct.coeff_modulus_size() != 1) {
      throw std::logic_error("HeServer::H2A: unexpected ciphertext shape");
    }

    std::uint64_t* b = ct.data(0);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t value = c * n + i;
      if (value < count) {
        shares[value] = static_cast<std::uint32_t>(ScaleRound(b[i], t, q));
      }
      b[i] = 0;  // the client receives (0, a)
    }
  }
  return shares;
}

}  // namespace caracal::server
