// SPDX-License-Identifier: Apache-2.0
// The bin-min tournament follows OpenPanther's BatchMinProtocol
// (experimental/panther/protocol/batch_min.cc: ComputeWithIndex, DReLU,
// Select) in method; written independently against SPU's API, not adapted.
#include "src/mpc/secure_topk.hpp"

#include <memory>
#include <stdexcept>
#include <string>

#include "libspu/core/context.h"
#include "libspu/core/ndarray_ref.h"
#include "libspu/core/type.h"
#include "libspu/mpc/cheetah/nonlinear/compare_prot.h"
#include "libspu/mpc/cheetah/ot/basic_ot_prot.h"
#include "libspu/mpc/cheetah/state.h"
#include "libspu/mpc/cheetah/type.h"
#include "yacl/link/context.h"

namespace caracal::mpc {

namespace {

using spu::NdArrayRef;
using spu::mpc::cheetah::BasicOTProtocols;
using Vec = std::vector<std::uint32_t>;

constexpr spu::FieldType kField = spu::FieldType::FM32;

NdArrayRef ToArray(const Vec& v, const spu::Type& type) {
  NdArrayRef out(type, {static_cast<int64_t>(v.size())});
  spu::NdArrayView<std::uint32_t> view(out);
  for (std::size_t i = 0; i < v.size(); ++i) {
    view[i] = v[i];
  }
  return out;
}

Vec ToVec(const NdArrayRef& a) {
  Vec out(static_cast<std::size_t>(a.numel()));
  spu::NdArrayView<const std::uint32_t> view(a);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = view[i];
  }
  return out;
}

const spu::Type& RingType() {
  static const spu::Type type = spu::makeType<spu::RingTy>(kField);
  return type;
}

// Boolean shares of MSB(x), i.e. [x < 0] for x shared mod 2^bits as a
// bits-bit two's-complement number (OpenPanther DReLU). With
// x = x0 + x1 and m = 2^(bits-1) - 1:
//   MSB(x) = MSB(x0) ^ MSB(x1) ^ [ (x0 & m) + (x1 & m) > m ],
// and the carry is a millionaire comparison (x0 & m) > (m - x1) & m, run
// with Cheetah's OT-based CompareProtocol.
Vec MsbShares(Session& session, const Vec& x, std::size_t bits,
              std::size_t radix) {
  if (x.empty()) {
    return {};
  }
  const std::uint32_t m = (std::uint32_t{1} << (bits - 1)) - 1;
  Vec adjusted(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    adjusted[i] = session.rank() == 0 ? (x[i] & m) : ((m - x[i]) & m);
  }
  const NdArrayRef carry = spu::mpc::cheetah::TiledDispatchOTFunc(
      session.kernel(), ToArray(adjusted, RingType()),
      [&](const NdArrayRef& in, const std::shared_ptr<BasicOTProtocols>& ot) {
        spu::mpc::cheetah::CompareProtocol prot(ot, radix);
        return prot.Compute(in, /*greater_than=*/true, bits - 1);
      });
  Vec msb = ToVec(carry);
  for (std::size_t i = 0; i < x.size(); ++i) {
    msb[i] = (msb[i] & 1U) ^ ((x[i] >> (bits - 1)) & 1U);
  }
  return msb;
}

// Arithmetic shares of bit * msg, from boolean shares of bit and arithmetic
// shares of msg (Cheetah's OT multiplexer).
Vec Select(Session& session, const Vec& bit_shares, const Vec& msg) {
  if (msg.empty()) {
    return {};
  }
  const spu::Type bool_type =
      spu::makeType<spu::mpc::cheetah::BShrTy>(kField, 1);
  const NdArrayRef out = spu::mpc::cheetah::TiledDispatchOTFunc(
      session.kernel(), ToArray(msg, RingType()),
      ToArray(bit_shares, bool_type),
      [](const NdArrayRef& m, const NdArrayRef& b,
         const std::shared_ptr<BasicOTProtocols>& ot) {
        return ot->Multiplexer(m, b);
      });
  return ToVec(out);
}

void CheckBits(std::size_t bits) {
  if (bits < 2 || bits > 31) {
    throw std::invalid_argument("mpc: bits must be in [2, 31]");
  }
}

}  // namespace

SharedPairs SecureBinMin(Session& session, const SharedPairs& mine,
                         std::size_t num_bins,
                         const SecureMinOptions& options) {
  const std::size_t n = mine.values.size();
  if (n == 0 || mine.ids.size() != n) {
    throw std::invalid_argument(
        "SecureBinMin: values and ids must be non-empty and equal in length");
  }
  if (num_bins == 0 || num_bins > n) {
    throw std::invalid_argument("SecureBinMin: num_bins out of range");
  }
  CheckBits(options.bits);
  const std::size_t bits = options.bits;
  const std::uint32_t mask = (std::uint32_t{1} << bits) - 1;

  // Layout: num_bins rows of `width` slots; item i at row i % num_bins, slot
  // i / num_bins. Short rows are padded with a shared value that loses every
  // comparison: the server contributes 2^(bits-1) - 1, the client 0.
  const std::size_t width = (n + num_bins - 1) / num_bins;
  const std::uint32_t pad =
      session.rank() == kServerRank ? (std::uint32_t{1} << (bits - 1)) - 1 : 0;
  Vec val(num_bins * width, pad);
  Vec id(num_bins * width, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t at = (i % num_bins) * width + i / num_bins;
    val[at] = mine.values[i] & mask;
    id[at] = mine.ids[i] & mask;
  }

  // Tournament: compare the first half of every row with its second half.
  // With an odd count the middle slot is compared with itself and survives.
  std::size_t level = width;
  while (level > 1) {
    const std::size_t half = level / 2;
    const std::size_t cmp = level - half;
    Vec a_val(num_bins * cmp), b_val(num_bins * cmp);
    Vec a_id(num_bins * cmp), b_id(num_bins * cmp);
    for (std::size_t r = 0; r < num_bins; ++r) {
      for (std::size_t j = 0; j < cmp; ++j) {
        a_val[r * cmp + j] = val[r * level + j];
        b_val[r * cmp + j] = val[r * level + half + j];
        a_id[r * cmp + j] = id[r * level + j];
        b_id[r * cmp + j] = id[r * level + half + j];
      }
    }

    // Local: shares of a - b, for values and ids.
    const std::size_t m = a_val.size();
    Vec diff(2 * m);
    for (std::size_t i = 0; i < m; ++i) {
      diff[i] = (a_val[i] - b_val[i]) & mask;
      diff[m + i] = (a_id[i] - b_id[i]) & mask;
    }

    // Secure: s = [a < b]; then min = s * (a - b) + b, for value and id
    // together in one multiplexer call.
    const Vec s = MsbShares(session, Vec(diff.begin(), diff.begin() + m), bits,
                            options.compare_radix);
    Vec s2(2 * m);
    for (std::size_t i = 0; i < m; ++i) {
      s2[i] = s[i];
      s2[m + i] = s[i];
    }
    const Vec picked = Select(session, s2, diff);

    Vec next_val(m), next_id(m);
    for (std::size_t i = 0; i < m; ++i) {
      next_val[i] = (picked[i] + b_val[i]) & mask;
      next_id[i] = (picked[m + i] + b_id[i]) & mask;
    }
    val = std::move(next_val);
    id = std::move(next_id);
    level = cmp;
  }
  return SharedPairs{std::move(val), std::move(id)};
}

SharedPairs ApproxTopK(Session& session, const SharedPairs& mine, std::size_t k,
                       std::size_t num_bins, const SecureMinOptions& options) {
  if (k == 0 || num_bins < k || num_bins > mine.values.size()) {
    throw std::invalid_argument(
        "ApproxTopK: need 1 <= k <= num_bins <= item count");
  }
  SharedPairs winners = SecureBinMin(session, mine, num_bins, options);
  // Stand-in for Panther's exact top-k over the bin minima (not implemented
  // yet): a second bin-min round down to k.
  if (num_bins > k) {
    winners = SecureBinMin(session, winners, k, options);
  }
  return winners;
}

std::vector<std::uint32_t> RevealTo(Session& session,
                                    std::span<const std::uint32_t> shares,
                                    std::size_t receiver_rank,
                                    std::size_t bits) {
  CheckBits(bits);
  yacl::link::Context& link = session.link();
  const std::string tag = "caracal_reveal";
  if (session.rank() != receiver_rank) {
    link.Send(session.peer(),
              yacl::ByteContainerView(shares.data(),
                                      shares.size() * sizeof(std::uint32_t)),
              tag);
    return {};
  }
  const yacl::Buffer theirs = link.Recv(session.peer(), tag);
  if (static_cast<std::size_t>(theirs.size()) !=
      shares.size() * sizeof(std::uint32_t)) {
    throw std::runtime_error("RevealTo: peer sent the wrong number of shares");
  }
  const auto* other = theirs.data<std::uint32_t>();
  const std::uint32_t mask = (std::uint32_t{1} << bits) - 1;
  std::vector<std::uint32_t> out(shares.size());
  for (std::size_t i = 0; i < shares.size(); ++i) {
    out[i] = (shares[i] + other[i]) & mask;
  }
  return out;
}

}  // namespace caracal::mpc
