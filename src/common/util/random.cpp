#include "src/common/util/random.hpp"

#include <limits>
#include <random>
#include <stdexcept>

#include "absl/types/span.h"
#include "yacl/crypto/block_cipher/symmetric_crypto.h"
#include "yacl/crypto/rand/rand.h"

namespace caracal::common::util {

std::vector<std::float32_t> UniformTable(std::size_t dims, std::size_t num_vecs,
                                         std::uint64_t seed) {
  if (dims == 0 || num_vecs == 0) {
    throw std::invalid_argument("UniformTable: dims and num_vecs must be > 0");
  }
  if (num_vecs > std::numeric_limits<std::size_t>::max() / dims) {
    throw std::length_error("UniformTable: dims * num_vecs overflows size_t");
  }

  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> uniform(0.0F, 1.0F);

  std::vector<std::float32_t> table(dims * num_vecs);
  for (auto& value : table) {
    value = static_cast<std::float32_t>(uniform(rng));
  }
  return table;
}

using yacl::crypto::SymmetricCrypto;

AesCtrRng::AesCtrRng()
    : aes_(std::make_unique<SymmetricCrypto>(
          SymmetricCrypto::CryptoType::AES128_ECB,
          yacl::crypto::SecureRandU128())) {}

AesCtrRng::~AesCtrRng() = default;

AesCtrRng::result_type AesCtrRng::operator()() {
  if (next_ == 2 * kBatchBlocks) {
    Refill();
  }
  const unsigned __int128 block = blocks_[next_ / 2];
  const auto half = next_ % 2 == 0 ? block : block >> 64;
  ++next_;
  return static_cast<result_type>(half);
}

void AesCtrRng::Refill() {
  std::array<unsigned __int128, kBatchBlocks> counters;
  for (auto& c : counters) {
    c = counter_++;
  }
  aes_->Encrypt(absl::MakeConstSpan(counters), absl::MakeSpan(blocks_));
  next_ = 0;
}

}  // namespace caracal::common::util
