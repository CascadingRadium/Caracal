#include "src/common/mpc/secure_topk.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "emp-sh2pc/sh_eva.h"
#include "emp-sh2pc/sh_gen.h"
#include "libspu/core/context.h"
#include "libspu/core/ndarray_ref.h"
#include "libspu/core/type.h"
#include "libspu/mpc/cheetah/nonlinear/compare_prot.h"
#include "libspu/mpc/cheetah/ot/basic_ot_prot.h"
#include "libspu/mpc/cheetah/state.h"
#include "libspu/mpc/cheetah/type.h"
#include "yacl/base/buffer.h"
#include "yacl/link/context.h"

#pragma GCC diagnostic ignored "-Wignored-attributes"

namespace caracal::common::mpc {

namespace {

using Vec = std::vector<std::uint32_t>;

using spu::NdArrayRef;
using spu::mpc::cheetah::BasicOTProtocols;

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
        return prot.Compute(in, true, bits - 1);
      });
  Vec msb = ToVec(carry);
  for (std::size_t i = 0; i < x.size(); ++i) {
    msb[i] = (msb[i] & 1U) ^ ((x[i] >> (bits - 1)) & 1U);
  }
  return msb;
}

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

using emp::block;
using Word = std::vector<block>;

constexpr std::string_view kTag = "caracal_exact_topk";
constexpr std::size_t kChunkBytes = std::size_t{1} << 20;

class LinkIO final : public emp::IOChannel<LinkIO> {
 public:
  LinkIO(yacl::link::Context& link, std::size_t peer)
      : link_(link), peer_(peer) {}

  void send_data_internal(const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    while (size > 0) {
      const std::size_t take = std::min(size, kChunkBytes - out_.size());
      out_.insert(out_.end(), bytes, bytes + take);
      bytes += take;
      size -= take;
      if (out_.size() == kChunkBytes) {
        flush();
      }
    }
  }
  void recv_data_internal(void* data, std::size_t size) {
    flush();
    auto* bytes = static_cast<std::uint8_t*>(data);
    while (size > 0) {
      if (in_used_ == static_cast<std::size_t>(in_.size())) {
        in_ = link_.Recv(peer_, kTag);
        in_used_ = 0;
      }
      const std::size_t take =
          std::min(size, static_cast<std::size_t>(in_.size()) - in_used_);
      std::memcpy(bytes, in_.data<std::uint8_t>() + in_used_, take);
      in_used_ += take;
      bytes += take;
      size -= take;
    }
  }
  void flush() {
    if (out_.empty()) {
      return;
    }
    link_.SendAsync(peer_, yacl::Buffer(out_.data(), out_.size()), kTag);
    out_.clear();
  }
  void Finish() {
    flush();
    if (in_used_ != static_cast<std::size_t>(in_.size())) {
      throw std::runtime_error(
          "ExactTopK: the peer sent more than the protocol reads");
    }
  }

 private:
  yacl::link::Context& link_;
  std::size_t peer_;
  std::vector<std::uint8_t> out_;
  yacl::Buffer in_;
  std::size_t in_used_ = 0;
};

class GarbledCircuit {
 public:
  GarbledCircuit(LinkIO& io, bool garbler) : garbler_(garbler) {
    if (garbler) {
      auto gen = std::make_unique<emp::HalfGateGen<LinkIO>>(&io);
      protocol_ = std::make_unique<emp::SemiHonestGen<LinkIO>>(&io, gen.get());
      circuit_ = std::move(gen);
    } else {
      auto eva = std::make_unique<emp::HalfGateEva<LinkIO>>(&io);
      protocol_ = std::make_unique<emp::SemiHonestEva<LinkIO>>(&io, eva.get());
      circuit_ = std::move(eva);
    }
    zero_ = circuit_->public_label(false);
    one_ = circuit_->public_label(true);
  }

  std::vector<Word> Feed(int party, std::span<const std::uint32_t> plain,
                         std::size_t count, std::size_t bits) {
    const std::size_t total = count * bits;
    std::vector<block> labels(total);
    std::unique_ptr<bool[]> plain_bits;
    if (!plain.empty()) {
      plain_bits = std::make_unique<bool[]>(total);
      for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = 0; j < bits; ++j) {
          plain_bits[i * bits + j] = ((plain[i] >> j) & 1U) != 0;
        }
      }
    }
    protocol_->feed(labels.data(), party, plain_bits.get(),
                    static_cast<int>(total));
    std::vector<Word> words(count);
    for (std::size_t i = 0; i < count; ++i) {
      words[i].assign(
          labels.begin() + static_cast<std::ptrdiff_t>(i * bits),
          labels.begin() + static_cast<std::ptrdiff_t>((i + 1) * bits));
    }
    return words;
  }
  Vec RevealToEvaluator(std::span<const Word> words) {
    std::vector<block> labels;
    for (const Word& w : words) {
      labels.insert(labels.end(), w.begin(), w.end());
    }
    auto plain_bits = std::make_unique<bool[]>(labels.size());
    protocol_->reveal(plain_bits.get(), emp::BOB, labels.data(),
                      static_cast<int>(labels.size()));
    if (garbler_) {
      return {};
    }
    Vec values(words.size(), 0);
    std::size_t at = 0;
    for (std::size_t i = 0; i < words.size(); ++i) {
      for (std::size_t j = 0; j < words[i].size(); ++j, ++at) {
        values[i] |= static_cast<std::uint32_t>(plain_bits[at]) << j;
      }
    }
    return values;
  }
  Word Constant(std::uint32_t value, std::size_t bits) const {
    Word w(bits);
    for (std::size_t j = 0; j < bits; ++j) {
      w[j] = ((value >> j) & 1U) != 0 ? one_ : zero_;
    }
    return w;
  }
  Word Add(const Word& x, const Word& y) { return AddWithCarry(x, y, zero_); }
  Word Sub(const Word& x, const Word& y) {
    Word not_y(y.size());
    for (std::size_t j = 0; j < y.size(); ++j) {
      not_y[j] = y[j] ^ one_;
    }
    return AddWithCarry(x, not_y, one_);
  }
  block Greater(const Word& x, const Word& y) {
    block gt = zero_;
    for (std::size_t j = 0; j < x.size(); ++j) {
      gt = x[j] ^ And(x[j] ^ gt, y[j] ^ gt);
    }
    return gt;
  }
  void SwapIf(block swap, Word& x, Word& y) {
    for (std::size_t j = 0; j < x.size(); ++j) {
      const block d = And(swap, x[j] ^ y[j]);
      x[j] = x[j] ^ d;
      y[j] = y[j] ^ d;
    }
  }

 private:
  block And(const block& a, const block& b) { return circuit_->and_gate(a, b); }
  Word AddWithCarry(const Word& x, const Word& y, block carry) {
    Word sum(x.size());
    for (std::size_t j = 0; j < x.size(); ++j) {
      sum[j] = x[j] ^ y[j] ^ carry;
      if (j + 1 < x.size()) {
        carry = carry ^ And(x[j] ^ carry, y[j] ^ carry);
      }
    }
    return sum;
  }
  bool garbler_;
  std::unique_ptr<emp::CircuitExecution> circuit_;
  std::unique_ptr<emp::ProtocolExecution> protocol_;
  block zero_;
  block one_;
};

struct Items {
  std::vector<Word> values;
  std::vector<Word> ids;
};

void CompareSwap(GarbledCircuit& gc, Items& items, std::size_t i, std::size_t j,
                 bool ascending) {
  const block swap = ascending ? gc.Greater(items.values[i], items.values[j])
                               : gc.Greater(items.values[j], items.values[i]);
  gc.SwapIf(swap, items.values[i], items.values[j]);
  gc.SwapIf(swap, items.ids[i], items.ids[j]);
}

std::size_t PowerOfTwoBelow(std::size_t n) {
  std::size_t p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p >> 1;
}

void OddEvenMergeSort(GarbledCircuit& gc, Items& items, std::size_t lo,
                      std::size_t n, bool ascending) {
  const std::size_t top = PowerOfTwoBelow(n);
  for (std::size_t p = top; p > 0; p >>= 1) {
    std::size_t q = top;
    std::size_t r = 0;
    std::size_t d = p;
    while (d > 0) {
      for (std::size_t i = 0; i + d < n; ++i) {
        if ((i & p) == r) {
          CompareSwap(gc, items, lo + i, lo + i + d, ascending);
        }
      }
      d = q - p;
      q >>= 1;
      r = p;
    }
  }
}

void BitonicMerge(GarbledCircuit& gc, Items& items, std::size_t lo,
                  std::size_t n, bool ascending) {
  if (n <= 1) {
    return;
  }
  const std::size_t m = PowerOfTwoBelow(n);
  for (std::size_t i = lo; i < lo + n - m; ++i) {
    CompareSwap(gc, items, i, i + m, ascending);
  }
  BitonicMerge(gc, items, lo, m, ascending);
  BitonicMerge(gc, items, lo + m, n - m, ascending);
}

void SelectSmallest(GarbledCircuit& gc, Items& items, std::size_t k) {
  std::size_t blocks = items.values.size() / k;
  for (std::size_t b = 0; b < blocks; ++b) {
    OddEvenMergeSort(gc, items, b * k, k, false);
  }
  while (blocks > 1) {
    for (std::size_t i = 0; i < blocks / 2; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        CompareSwap(gc, items, i * k + j, blocks * k - i * k - j - 1, true);
      }
    }
    blocks = (blocks + 1) / 2;
    for (std::size_t b = 0; b < blocks; ++b) {
      BitonicMerge(gc, items, b * k, k, false);
    }
  }
}

void CheckSameShape(Session& session, std::size_t n, std::size_t k,
                    std::size_t bits) {
  const std::array<std::uint64_t, 3> mine = {n, k, bits};
  yacl::link::Context& link = session.link();
  link.SendAsync(session.peer(),
                 yacl::ByteContainerView(mine.data(), sizeof(mine)), kTag);
  const yacl::Buffer theirs = link.Recv(session.peer(), kTag);
  if (static_cast<std::size_t>(theirs.size()) != sizeof(mine) ||
      std::memcmp(theirs.data<std::uint8_t>(), mine.data(), sizeof(mine)) !=
          0) {
    throw std::runtime_error(
        "ExactTopK: the two parties disagree on n, k or bits");
  }
}

}  // namespace

SecureTopK::SecureTopK(Session& session, SecureTopKOptions options)
    : session_(session), options_(options) {
  CheckBits(options_.bits);
  if (options_.compare_radix < 1 || options_.compare_radix > 4) {
    throw std::invalid_argument("SecureTopK: compare_radix must be in [1, 4]");
  }
}

SharedPairs SecureTopK::ApproxTopK(const SharedPairs& mine, std::size_t k,
                                   std::size_t num_bins) {
  if (k == 0 || num_bins < k || num_bins > mine.values.size()) {
    throw std::invalid_argument(
        "SecureTopK::ApproxTopK: need 1 <= k <= num_bins <= item count");
  }
  SharedPairs winners = BinMin(mine, num_bins);
  if (num_bins > k) {
    winners = ExactTopK(winners, k);
  }
  return winners;
}

SharedPairs SecureTopK::ExactTopK(const SharedPairs& mine, std::size_t k) {
  const std::size_t n = mine.values.size();
  const std::size_t bits = options_.bits;
  if (n == 0 || mine.ids.size() != n) {
    throw std::invalid_argument(
        "SecureTopK::ExactTopK: values and ids must be non-empty and equal "
        "in length");
  }
  if (k == 0 || k > n) {
    throw std::invalid_argument("SecureTopK::ExactTopK: need 1 <= k <= n");
  }
  if ((2 * n + 2 * k) * bits >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("SecureTopK::ExactTopK: too many items");
  }
  CheckSameShape(session_, n, k, bits);

  const bool garbler = session_.rank() == kServerRank;
  const std::uint32_t mask = (std::uint32_t{1} << bits) - 1;

  Vec inputs(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    inputs[i] = mine.values[i] & mask;
    inputs[n + i] = mine.ids[i] & mask;
  }
  Vec masks;
  if (garbler) {
    masks.resize(2 * k);
    emp::PRG prg;
    prg.random_data(masks.data(),
                    static_cast<int>(masks.size() * sizeof(std::uint32_t)));
    for (std::uint32_t& r : masks) {
      r &= mask;
    }
    inputs.insert(inputs.end(), masks.begin(), masks.end());
  }

  LinkIO io(session_.link(), session_.peer());
  GarbledCircuit gc(io, garbler);
  const Vec none;
  const std::vector<Word> server_in =
      gc.Feed(emp::ALICE, garbler ? inputs : none, 2 * n + 2 * k, bits);
  const std::vector<Word> client_in =
      gc.Feed(emp::BOB, garbler ? none : inputs, 2 * n, bits);

  const std::size_t padded = (n + k - 1) / k * k;
  Items items;
  items.values.reserve(padded);
  items.ids.reserve(padded);
  for (std::size_t i = 0; i < n; ++i) {
    items.values.push_back(gc.Add(server_in[i], client_in[i]));
    items.ids.push_back(gc.Add(server_in[n + i], client_in[n + i]));
  }
  for (std::size_t i = n; i < padded; ++i) {
    items.values.push_back(gc.Constant(mask, bits));
    items.ids.push_back(gc.Constant(0, bits));
  }

  SelectSmallest(gc, items, k);

  std::vector<Word> masked(2 * k);
  for (std::size_t t = 0; t < k; ++t) {
    const std::size_t at = k - 1 - t;
    masked[t] = gc.Sub(items.values[at], server_in[2 * n + t]);
    masked[k + t] = gc.Sub(items.ids[at], server_in[2 * n + k + t]);
  }
  const Vec opened = gc.RevealToEvaluator(masked);
  io.Finish();

  const Vec& shares = garbler ? masks : opened;
  return SharedPairs{Vec(shares.begin(), shares.begin() + k),
                     Vec(shares.begin() + k, shares.end())};
}

SharedPairs SecureTopK::BinMin(const SharedPairs& mine, std::size_t num_bins) {
  const std::size_t n = mine.values.size();
  if (n == 0 || mine.ids.size() != n) {
    throw std::invalid_argument(
        "SecureTopK: values and ids must be non-empty and equal in length");
  }
  if (num_bins == 0 || num_bins > n) {
    throw std::invalid_argument("SecureTopK: num_bins out of range");
  }
  const std::size_t bits = options_.bits;
  const std::uint32_t mask = (std::uint32_t{1} << bits) - 1;

  const std::size_t width = (n + num_bins - 1) / num_bins;
  const std::uint32_t pad =
      session_.rank() == kServerRank ? (std::uint32_t{1} << (bits - 1)) - 1 : 0;
  Vec val(num_bins * width, pad);
  Vec id(num_bins * width, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t at = (i % num_bins) * width + i / num_bins;
    val[at] = mine.values[i] & mask;
    id[at] = mine.ids[i] & mask;
  }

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

    const std::size_t m = a_val.size();
    Vec diff(2 * m);
    for (std::size_t i = 0; i < m; ++i) {
      diff[i] = (a_val[i] - b_val[i]) & mask;
      diff[m + i] = (a_id[i] - b_id[i]) & mask;
    }

    const Vec s = MsbShares(session_, Vec(diff.begin(), diff.begin() + m), bits,
                            options_.compare_radix);
    Vec s2(2 * m);
    for (std::size_t i = 0; i < m; ++i) {
      s2[i] = s[i];
      s2[m + i] = s[i];
    }
    const Vec picked = Select(session_, s2, diff);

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

}  // namespace caracal::common::mpc
