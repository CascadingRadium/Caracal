#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/common/mpc/session.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/quant/quantizer.hpp"

namespace caracal::common::mpc {

[[nodiscard]] constexpr std::size_t ShareBitsFor(std::uint64_t max_value) {
  std::size_t bits = 2;
  while (max_value >= (std::uint64_t{1} << (bits - 1)) - 1) {
    ++bits;
  }
  return bits;
}

inline constexpr std::size_t kDefaultShareBits =
    ShareBitsFor(quant::MaxQuantizedDistance(pir::kMaxDims));

struct SharedPairs {
  std::vector<std::uint32_t> values;
  std::vector<std::uint32_t> ids;
};

struct SecureTopKOptions {
  std::size_t bits = kDefaultShareBits;
  std::size_t compare_radix = 4;
};

class SecureTopK {
 public:
  explicit SecureTopK(Session& session, SecureTopKOptions options = {});

  [[nodiscard]] SharedPairs ApproxTopK(const SharedPairs& mine, std::size_t k,
                                       std::size_t num_bins);
  [[nodiscard]] SharedPairs ExactTopK(const SharedPairs& mine, std::size_t k);

 private:
  [[nodiscard]] SharedPairs BinMin(const SharedPairs& mine,
                                   std::size_t num_bins);
  Session& session_;
  SecureTopKOptions options_;
};

[[nodiscard]] std::vector<std::uint32_t> RevealTo(
    Session& session, std::span<const std::uint32_t> shares,
    std::size_t receiver_rank, std::size_t bits = kDefaultShareBits);

}  // namespace caracal::common::mpc
