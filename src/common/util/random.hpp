#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace yacl::crypto {
class SymmetricCrypto;
}

namespace caracal::common::util {

class AesCtrRng {
 public:
  AesCtrRng();
  ~AesCtrRng();
  AesCtrRng(const AesCtrRng&) = delete;
  AesCtrRng& operator=(const AesCtrRng&) = delete;

  using result_type = std::uint64_t;
  result_type operator()();
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() {
    return std::numeric_limits<result_type>::max();
  }

 private:
  static constexpr std::size_t kBatchBlocks = 512;
  void Refill();
  std::unique_ptr<yacl::crypto::SymmetricCrypto> aes_;
  unsigned __int128 counter_ = 0;
  std::array<unsigned __int128, kBatchBlocks> blocks_{};
  std::size_t next_ = 2 * kBatchBlocks;
};

}  // namespace caracal::common::util
