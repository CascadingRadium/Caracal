#include "src/common/mpc/point_distances.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "libspu/core/context.h"
#include "libspu/core/ndarray_ref.h"
#include "libspu/core/type.h"
#include "libspu/mpc/cheetah/ot/basic_ot_prot.h"
#include "libspu/mpc/cheetah/state.h"
#include "src/common/pir/pack_layout.hpp"
#include "yacl/crypto/rand/rand.h"

namespace caracal::common::mpc {

namespace {

using Vec = std::vector<std::uint32_t>;

using common::pir::kIdBytes;
using common::pir::kNormBytes;
using common::pir::kPadBits;
using common::pir::kPirPlainBits;
using common::pir::kUnpaddedBits;
using common::pir::PackedPointValues;
using spu::NdArrayRef;
using spu::mpc::cheetah::BasicOTProtocols;

constexpr spu::FieldType kField = spu::FieldType::FM32;
constexpr std::size_t kChoices = std::size_t{1} << kPadBits;
constexpr std::uint32_t kPirMask = (std::uint32_t{1} << kPirPlainBits) - 1;
constexpr std::uint32_t kPadMask = (std::uint32_t{1} << kPadBits) - 1;
constexpr std::uint32_t kUnpaddedMask = (std::uint32_t{1} << kUnpaddedBits) - 1;
constexpr std::size_t kSplitBit = kUnpaddedBits - 1;
constexpr std::uint32_t kLowMask = (std::uint32_t{1} << kSplitBit) - 1;
constexpr std::uint32_t kShareMask =
    (std::uint32_t{1} << kDefaultShareBits) - 1;

const spu::Type& RingType() {
  static const spu::Type type = spu::makeType<spu::RingTy>(kField);
  return type;
}

NdArrayRef ToArray(const Vec& v) {
  NdArrayRef out(RingType(), {static_cast<int64_t>(v.size())});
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

// 0, 1, ..., n - 1: what the OT workers are tiled over, so each tile knows
// which values it holds.
NdArrayRef Positions(std::size_t n) {
  Vec v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] = static_cast<std::uint32_t>(i);
  }
  return ToArray(v);
}

std::size_t NumPoints(std::size_t values, std::size_t dims) {
  const std::size_t width = PackedPointValues(dims);
  if (values == 0 || values % width != 0) {
    throw std::invalid_argument(
        "PointDistances: shares must be a non-empty run of whole points");
  }
  return values / width;
}

// Step 1, server: one 1-out-of-4 OT per value, sending messages[4i + c].
void UnpadSend(Session& session, const Vec& messages) {
  const std::size_t n = messages.size() / kChoices;
  (void)spu::mpc::cheetah::TiledDispatchOTFunc(
      session.kernel(), Positions(n),
      [&](const NdArrayRef& at, const std::shared_ptr<BasicOTProtocols>& ot) {
        const Vec pos = ToVec(at);
        Vec msg(pos.size() * kChoices);
        for (std::size_t i = 0; i < pos.size(); ++i) {
          for (std::size_t c = 0; c < kChoices; ++c) {
            msg[i * kChoices + c] = messages[pos[i] * kChoices + c];
          }
        }
        ot->GetSenderCOT()->SendCMCC(absl::MakeConstSpan(msg), kChoices,
                                     kUnpaddedBits);
        ot->GetSenderCOT()->Flush();
        return ToArray(Vec(pos.size(), 0));
      });
}

// Step 1, client: receives messages[4i + choices[i]] for every value.
Vec UnpadRecv(Session& session, const std::vector<std::uint8_t>& choices) {
  return ToVec(spu::mpc::cheetah::TiledDispatchOTFunc(
      session.kernel(), Positions(choices.size()),
      [&](const NdArrayRef& at, const std::shared_ptr<BasicOTProtocols>& ot) {
        const Vec pos = ToVec(at);
        std::vector<std::uint8_t> mine(pos.size());
        for (std::size_t i = 0; i < pos.size(); ++i) {
          mine[i] = choices[pos[i]];
        }
        Vec got(pos.size());
        ot->GetReceiverCOT()->RecvCMCC(absl::MakeConstSpan(mine), kChoices,
                                       absl::MakeSpan(got), kUnpaddedBits);
        return ToArray(got);
      }));
}

// Step 3, client: shares of weights[i] * (m_c xor m_s).
Vec WrapSend(Session& session, const Vec& weights, const Vec& msb) {
  Vec corr(weights.size());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    corr[i] = weights[i] * (1 - 2 * msb[i]);
  }
  Vec out = ToVec(spu::mpc::cheetah::TiledDispatchOTFunc(
      session.kernel(), ToArray(corr),
      [](const NdArrayRef& m, const std::shared_ptr<BasicOTProtocols>& ot) {
        return ot->PrivateMulxSend(m);
      }));
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] += weights[i] * msb[i];
  }
  return out;
}

// Step 3, server.
Vec WrapRecv(Session& session, const Vec& msb) {
  return ToVec(spu::mpc::cheetah::TiledDispatchOTFunc(
      session.kernel(), ToArray(Vec(msb.size(), 0)), ToArray(msb),
      [](const NdArrayRef& m, const NdArrayRef& b,
         const std::shared_ptr<BasicOTProtocols>& ot) {
        return ot->PrivateMulxRecv(m, b);
      }));
}

// Step 4 for one party: `low` and `wrap` per value, `local_ip` the party's
// share of <q, low_c> + <q, low_s> (client: its own term plus its H2A share;
// server: its H2A share), `base` what the party adds to its distance share.
SharedPairs Assemble(std::size_t dims, const Vec& low, const Vec& wrap,
                     const Vec& local_ip, std::uint32_t base) {
  const std::size_t width = PackedPointValues(dims);
  const std::size_t points = local_ip.size();
  SharedPairs out{Vec(points), Vec(points)};
  const auto bytes = [&](std::size_t at, std::size_t count) {
    std::uint32_t value = 0;
    for (std::size_t b = 0; b < count; ++b) {
      value = (value << 8) + low[at + b] - (wrap[at + b] << kSplitBit);
    }
    return value;
  };
  for (std::size_t p = 0; p < points; ++p) {
    const std::size_t at = p * width;
    std::uint32_t wrapped = 0;
    for (std::size_t i = 0; i < dims; ++i) {
      wrapped += wrap[at + i];
    }
    const std::uint32_t ip = local_ip[p] - (wrapped << kSplitBit);
    const std::uint32_t norm = bytes(at + dims + kIdBytes, kNormBytes);
    out.values[p] = (base - 2 * ip + norm) & kShareMask;
    out.ids[p] = bytes(at + dims, kIdBytes) & kShareMask;
  }
  return out;
}

}  // namespace

PointDistances::PointDistances(Session& session, std::size_t dims)
    : session_(session), dims_(dims) {
  if (dims == 0) {
    throw std::invalid_argument("PointDistances: dims must be > 0");
  }
}

ServerPointShares PointDistances::PrepareServer(
    std::span<const std::uint32_t> pir_shares, std::size_t dims) {
  const std::size_t points = NumPoints(pir_shares.size(), dims);
  const std::size_t width = PackedPointValues(dims);
  const std::size_t n = pir_shares.size();
  const Vec masks = yacl::crypto::SecureRandVec<std::uint32_t>(n);

  ServerPointShares out;
  out.dims = dims;
  out.messages.resize(n * kChoices);
  out.low.resize(n);
  out.msb.resize(n);
  out.coordinate_rows.resize(points * dims);
  for (std::size_t j = 0; j < n; ++j) {
    const std::uint32_t a = pir_shares[j] & kPirMask;
    const std::uint32_t r = masks[j] & kUnpaddedMask;
    const std::uint32_t low_bits = a & kPadMask;
    for (std::uint32_t c = 0; c < kChoices; ++c) {
      const std::uint32_t carry = low_bits + c > kPadMask ? 1 : 0;
      out.messages[j * kChoices + c] = (r + carry) & kUnpaddedMask;
    }
    const std::uint32_t x = ((a >> kPadBits) - r) & kUnpaddedMask;
    out.low[j] = x & kLowMask;
    out.msb[j] = x >> kSplitBit;
  }
  for (std::size_t p = 0; p < points; ++p) {
    for (std::size_t i = 0; i < dims; ++i) {
      out.coordinate_rows[p * dims + i] = out.low[p * width + i];
    }
  }
  return out;
}

SharedPairs PointDistances::Client(
    std::span<const std::uint32_t> pir_shares,
    std::span<const std::uint32_t> query,
    std::span<const std::uint32_t> inner_products) {
  const std::size_t points = NumPoints(pir_shares.size(), dims_);
  if (query.size() != dims_ || inner_products.size() != points) {
    throw std::invalid_argument(
        "PointDistances::Client: need dims query values and one inner "
        "product per point");
  }
  const std::size_t width = PackedPointValues(dims_);
  const std::size_t n = pir_shares.size();

  std::vector<std::uint8_t> choices(n);
  for (std::size_t j = 0; j < n; ++j) {
    choices[j] = static_cast<std::uint8_t>(pir_shares[j] & kPadMask);
  }
  const Vec received = UnpadRecv(session_, choices);

  Vec low(n), msb(n), weights(n, 1);
  for (std::size_t j = 0; j < n; ++j) {
    const std::uint32_t a = pir_shares[j] & kPirMask;
    const std::uint32_t x = ((a >> kPadBits) + received[j]) & kUnpaddedMask;
    low[j] = x & kLowMask;
    msb[j] = x >> kSplitBit;
  }
  for (std::size_t p = 0; p < points; ++p) {
    for (std::size_t i = 0; i < dims_; ++i) {
      weights[p * width + i] = query[i];
    }
  }
  const Vec wrap = WrapSend(session_, weights, msb);

  std::uint32_t q2 = 0;
  for (const std::uint32_t v : query) {
    q2 += v * v;
  }
  Vec ip(points);
  for (std::size_t p = 0; p < points; ++p) {
    std::uint32_t own = 0;
    for (std::size_t i = 0; i < dims_; ++i) {
      own += query[i] * low[p * width + i];
    }
    ip[p] = own + inner_products[p];
  }
  return Assemble(dims_, low, wrap, ip, q2 + kDistanceOffset);
}

SharedPairs PointDistances::Server(
    const ServerPointShares& prepared,
    std::span<const std::uint32_t> inner_products) {
  if (prepared.dims != dims_) {
    throw std::invalid_argument("PointDistances::Server: dims mismatch");
  }
  const std::size_t points = NumPoints(prepared.low.size(), dims_);
  if (inner_products.size() != points) {
    throw std::invalid_argument(
        "PointDistances::Server: need one inner product per point");
  }
  UnpadSend(session_, prepared.messages);
  const Vec wrap = WrapRecv(session_, prepared.msb);
  return Assemble(dims_, prepared.low, wrap,
                  Vec(inner_products.begin(), inner_products.end()), 0);
}

}  // namespace caracal::common::mpc
