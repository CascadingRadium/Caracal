#include "src/common/pir/buckets.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include "absl/types/span.h"
#include "yacl/crypto/block_cipher/symmetric_crypto.h"

namespace caracal::common::pir {

namespace {

// The label hash's AES-128 key ("Caracal buckets!"). It is public: the layout
// only needs a hash that does not depend on the labels a query selects,
// which the per-query shuffle makes uniformly random.
constexpr unsigned __int128 kBucketHashKey =
    (static_cast<unsigned __int128>(0x4361726163616C20) << 64) |
    0x6275636B65747321;

psi::CuckooIndex::Options CheckedParams(std::size_t num_labels,
                                        std::size_t batch_size) {
  if (batch_size == 0 || batch_size > num_labels) {
    throw std::invalid_argument(
        "BucketLayout: needs 0 < batch_size <= num_labels");
  }
  if (num_labels > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("BucketLayout: labels must fit in uint32");
  }
  return psi::CuckooIndex::SelectParams(batch_size, 0, kBucketHashes);
}

}  // namespace

BucketLayout::BucketLayout(std::size_t num_labels, std::size_t batch_size)
    : options_(CheckedParams(num_labels, batch_size)), codes_(num_labels) {
  // code(s) = AES_k(s) xor s, as OpenPanther hashes item indices.
  for (std::size_t s = 0; s < num_labels; ++s) {
    codes_[s] = s;
  }
  std::vector<unsigned __int128> encrypted(num_labels);
  const yacl::crypto::SymmetricCrypto aes(
      yacl::crypto::SymmetricCrypto::CryptoType::AES128_ECB, kBucketHashKey);
  aes.Encrypt(absl::MakeConstSpan(codes_), absl::MakeSpan(encrypted));
  for (std::size_t s = 0; s < num_labels; ++s) {
    codes_[s] ^= encrypted[s];
  }

  // Every label in each distinct bucket its hashes pick: the bins
  // psi::CuckooIndex::Insert can place it in. Labels go in in order, so each
  // bucket comes out sorted.
  buckets_.resize(options_.NumBins());
  for (std::size_t s = 0; s < num_labels; ++s) {
    const psi::CuckooIndex::HashRoom room(codes_[s]);
    std::array<std::size_t, kBucketHashes> picked{};
    for (std::size_t i = 0; i < kBucketHashes; ++i) {
      picked[i] = room.GetHash(i) % buckets_.size();
      if (std::find(picked.begin(), picked.begin() + i, picked[i]) ==
          picked.begin() + i) {
        buckets_[picked[i]].push_back(static_cast<std::uint32_t>(s));
      }
    }
  }
  for (const std::vector<std::uint32_t>& labels : buckets_) {
    capacity_ = std::max(capacity_, labels.size());
  }
  ++capacity_;  // the padding cell
}

std::span<const std::uint32_t> BucketLayout::bucket(std::size_t b) const {
  return buckets_.at(b);
}

std::size_t BucketLayout::padding_cell(std::size_t b) const {
  return buckets_.at(b).size();
}

std::size_t BucketLayout::cell(std::size_t b, std::uint32_t label) const {
  const std::vector<std::uint32_t>& labels = buckets_.at(b);
  const auto it = std::lower_bound(labels.begin(), labels.end(), label);
  if (it == labels.end() || *it != label) {
    throw std::out_of_range("BucketLayout: the bucket does not list the label");
  }
  return static_cast<std::size_t>(it - labels.begin());
}

unsigned __int128 BucketLayout::code(std::uint32_t label) const {
  return codes_.at(label);
}

}  // namespace caracal::common::pir
