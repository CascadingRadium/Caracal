#include "src/common/util/random.hpp"


#include "absl/types/span.h"
#include "yacl/crypto/block_cipher/symmetric_crypto.h"
#include "yacl/crypto/rand/rand.h"

namespace caracal::common::util {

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
