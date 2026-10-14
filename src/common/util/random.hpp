#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdfloat>
#include <vector>

namespace yacl::crypto {
class SymmetricCrypto;
}

namespace caracal::common::util {

inline constexpr std::uint64_t kDefaultRandomSeed = 42;

[[nodiscard]] std::vector<std::float32_t> UniformTable(
    std::size_t dims, std::size_t num_vecs,
    std::uint64_t seed = kDefaultRandomSeed);

struct SeededRng {
  explicit SeededRng(std::uint64_t seed) : rng(seed) {}
  std::mutex mu;
  std::mt19937_64 rng;
};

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
  std::size_t next_ = 2 * kBatchBlocks;  // next 64-bit half to hand out
};

}  // namespace caracal::common::util
