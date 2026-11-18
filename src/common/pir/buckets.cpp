#include "src/common/pir/buckets.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "absl/types/span.h"
#include "yacl/crypto/block_cipher/symmetric_crypto.h"

namespace caracal::common::pir {

namespace {

constexpr unsigned __int128 kBucketHashKey =
    (static_cast<unsigned __int128>(0x4361726163616C20) << 64) |
    0x6275636B65747321;

std::size_t CheckedNumLabels(std::size_t num_labels, std::size_t batch_size) {
  if (batch_size == 0 || batch_size > num_labels) {
    throw std::invalid_argument(
        "BucketLayout: needs 0 < batch_size <= num_labels");
  }
  if (num_labels > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("BucketLayout: labels must fit in uint32");
  }
  return num_labels;
}

}  // namespace

BucketLayout::BucketLayout(std::size_t num_labels, std::size_t batch_size)
    : codes_(CheckedNumLabels(num_labels, batch_size)), buckets_(batch_size) {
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

  for (std::size_t s = 0; s < num_labels; ++s) {
    const auto label = static_cast<std::uint32_t>(s);
    buckets_[bucket_of(label)].push_back(label);
  }
  for (const std::vector<std::uint32_t>& labels : buckets_) {
    capacity_ = std::max(capacity_, labels.size());
  }
  ++capacity_;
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

std::size_t BucketLayout::bucket_of(std::uint32_t label) const {
  return static_cast<std::uint64_t>(code(label)) % buckets_.size();
}

}  // namespace caracal::common::pir
