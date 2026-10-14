#include "src/common/mpc/exact_topk.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "emp-sh2pc/sh_eva.h"
#include "emp-sh2pc/sh_gen.h"
#include "yacl/base/buffer.h"
#include "yacl/link/context.h"

namespace caracal::common::mpc {

namespace {

using emp::block;
using Vec = std::vector<std::uint32_t>;
// One integer's wire labels, least significant bit first.
using Word = std::vector<block>;

constexpr std::string_view kTag = "caracal_exact_topk";
// The channel sends at most this much in one link message.
constexpr std::size_t kChunkBytes = std::size_t{1} << 20;

// emp's byte stream over the session's yacl link. Writes are buffered and
// leave as one link message when the party next reads (or every
// kChunkBytes), so each change of direction costs one message, not one per
// emp call. yacl matches messages by order, so one protocol run must read
// exactly what the peer wrote; Finish() checks the read side.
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
    flush();  // the peer may be waiting for what this party wrote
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

  // Called by emp (OT) and by Finish().
  void flush() {
    if (out_.empty()) {
      return;
    }
    link_.SendAsync(peer_, yacl::Buffer(out_.data(), out_.size()), kTag);
    out_.clear();
  }

  // Ends a run: sends what is still buffered and checks that every byte the
  // peer sent was read.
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

// One party's half of the garbled circuit: emp's half-gates garbler (ALICE,
// the server) or evaluator (BOB, the client), and the semi-honest Yao input
// and output protocol (IKNP oblivious transfer for the evaluator's inputs).
// Integers are Words; XOR is free, every AND gate costs 32 bytes of table
// from the garbler to the evaluator.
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

  // Wire labels for `count` integers of `bits` bits supplied by `party`
  // (emp::ALICE or emp::BOB): `plain` holds them at that party and is empty
  // at the other. Both parties call this in the same order.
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

  // Opens `words` to the evaluator: their values there, nothing at the
  // garbler.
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

  // A public constant: no gates, no traffic.
  Word Constant(std::uint32_t value, std::size_t bits) const {
    Word w(bits);
    for (std::size_t j = 0; j < bits; ++j) {
      w[j] = ((value >> j) & 1U) != 0 ? one_ : zero_;
    }
    return w;
  }

  // x + y mod 2^bits: bits - 1 AND gates.
  Word Add(const Word& x, const Word& y) { return AddWithCarry(x, y, zero_); }

  // x - y = x + ~y + 1 mod 2^bits: bits - 1 AND gates.
  Word Sub(const Word& x, const Word& y) {
    Word not_y(y.size());
    for (std::size_t j = 0; j < y.size(); ++j) {
      not_y[j] = y[j] ^ one_;
    }
    return AddWithCarry(x, not_y, one_);
  }

  // [x > y] for unsigned x and y: bits AND gates. Bit by bit from the
  // bottom, gt = [low bits of x > low bits of y] becomes x_j where x_j and
  // y_j differ and stays gt where they agree: x_j ^ ((x_j ^ gt) & (y_j ^ gt)).
  block Greater(const Word& x, const Word& y) {
    block gt = zero_;
    for (std::size_t j = 0; j < x.size(); ++j) {
      gt = x[j] ^ And(x[j] ^ gt, y[j] ^ gt);
    }
    return gt;
  }

  // Swaps x and y where `swap` is 1: bits AND gates.
  void SwapIf(block swap, Word& x, Word& y) {
    for (std::size_t j = 0; j < x.size(); ++j) {
      const block d = And(swap, x[j] ^ y[j]);
      x[j] = x[j] ^ d;
      y[j] = y[j] ^ d;
    }
  }

 private:
  block And(const block& a, const block& b) { return circuit_->and_gate(a, b); }

  // Ripple carry; the carry out of bit j is MAJ(x_j, y_j, c) =
  // c ^ ((x_j ^ c) & (y_j ^ c)), and the top carry is dropped.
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
  // Declared before protocol_, which points at it, so it is destroyed after.
  std::unique_ptr<emp::CircuitExecution> circuit_;
  std::unique_ptr<emp::ProtocolExecution> protocol_;
  block zero_;
  block one_;
};

// The items the network moves around, as wire labels.
struct Items {
  std::vector<Word> values;
  std::vector<Word> ids;
};

// Orders items i < j: ascending leaves value i <= value j, descending
// value i >= value j; the ids move with their values.
void CompareSwap(GarbledCircuit& gc, Items& items, std::size_t i, std::size_t j,
                 bool ascending) {
  const block swap = ascending ? gc.Greater(items.values[i], items.values[j])
                               : gc.Greater(items.values[j], items.values[i]);
  gc.SwapIf(swap, items.values[i], items.values[j]);
  gc.SwapIf(swap, items.ids[i], items.ids[j]);
}

// The largest power of two below n (0 for n <= 1).
std::size_t PowerOfTwoBelow(std::size_t n) {
  std::size_t p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p >> 1;
}

// Sorts items [lo, lo + n), any n: Batcher's merge-exchange sort (Knuth,
// TAOCP vol. 3, §5.2.2, Algorithm M), as OpenPanther's oddEvenMergeSort.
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

// Sorts items [lo, lo + n) when they form a bitonic sequence of the shape
// the merge loop below produces (emp-tool's bitonic_merge, any n).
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

// Moves the k smallest items to [0, k), largest first (OpenPanther's
// BitonicTopk). The item count must be a multiple of k.
void SelectSmallest(GarbledCircuit& gc, Items& items, std::size_t k) {
  std::size_t blocks = items.values.size() / k;
  for (std::size_t b = 0; b < blocks; ++b) {
    OddEvenMergeSort(gc, items, b * k, k, /*ascending=*/false);
  }
  while (blocks > 1) {
    // Block i (descending) and block blocks-1-i read backwards (ascending)
    // form one bitonic sequence of 2k; the pairwise minima, which stay in
    // block i, are its k smallest. The other block is dropped.
    for (std::size_t i = 0; i < blocks / 2; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        CompareSwap(gc, items, i * k + j, blocks * k - i * k - j - 1,
                    /*ascending=*/true);
      }
    }
    blocks = (blocks + 1) / 2;  // an odd middle block passes through
    for (std::size_t b = 0; b < blocks; ++b) {
      BitonicMerge(gc, items, b * k, k, /*ascending=*/false);
    }
  }
}

// Both parties send (n, k, bits) and compare: a mismatch would otherwise
// make the two sides run different circuits.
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

ExactTopK::ExactTopK(Session& session, std::size_t bits)
    : session_(session), bits_(bits) {
  if (bits < 2 || bits > 31) {
    throw std::invalid_argument("ExactTopK: bits must be in [2, 31]");
  }
}

SharedPairs ExactTopK::Select(const SharedPairs& mine, std::size_t k) {
  const std::size_t n = mine.values.size();
  if (n == 0 || mine.ids.size() != n) {
    throw std::invalid_argument(
        "ExactTopK::Select: values and ids must be non-empty and equal in "
        "length");
  }
  if (k == 0 || k > n) {
    throw std::invalid_argument("ExactTopK::Select: need 1 <= k <= n");
  }
  // emp counts input and output bits in an int.
  if ((2 * n + 2 * k) * bits_ >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("ExactTopK::Select: too many items");
  }
  CheckSameShape(session_, n, k, bits_);

  const bool garbler = session_.rank() == kServerRank;
  const std::uint32_t mask = (std::uint32_t{1} << bits_) - 1;

  // This party's inputs: its value shares, then its id shares; the server
  // adds the fresh masks of the 2k output words (its output shares).
  Vec inputs(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    inputs[i] = mine.values[i] & mask;
    inputs[n + i] = mine.ids[i] & mask;
  }
  Vec masks;
  if (garbler) {
    masks.resize(2 * k);
    emp::PRG prg;  // seeded from the OS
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
      gc.Feed(emp::ALICE, garbler ? inputs : none, 2 * n + 2 * k, bits_);
  const std::vector<Word> client_in =
      gc.Feed(emp::BOB, garbler ? none : inputs, 2 * n, bits_);

  // The values and ids, added back up inside the circuit, padded to a
  // multiple of k with items (value 2^bits - 1) that lose every comparison.
  const std::size_t padded = (n + k - 1) / k * k;
  Items items;
  items.values.reserve(padded);
  items.ids.reserve(padded);
  for (std::size_t i = 0; i < n; ++i) {
    items.values.push_back(gc.Add(server_in[i], client_in[i]));
    items.ids.push_back(gc.Add(server_in[n + i], client_in[n + i]));
  }
  for (std::size_t i = n; i < padded; ++i) {
    items.values.push_back(gc.Constant(mask, bits_));
    items.ids.push_back(gc.Constant(0, bits_));
  }

  SelectSmallest(gc, items, k);

  // Outputs smallest first, masked: the client opens x - r, the server's
  // share is r.
  std::vector<Word> masked(2 * k);
  for (std::size_t t = 0; t < k; ++t) {
    const std::size_t at = k - 1 - t;  // SelectSmallest leaves them reversed
    masked[t] = gc.Sub(items.values[at], server_in[2 * n + t]);
    masked[k + t] = gc.Sub(items.ids[at], server_in[2 * n + k + t]);
  }
  const Vec opened = gc.RevealToEvaluator(masked);
  io.Finish();

  const Vec& shares = garbler ? masks : opened;
  return SharedPairs{Vec(shares.begin(), shares.begin() + k),
                     Vec(shares.begin() + k, shares.end())};
}

}  // namespace caracal::common::mpc
