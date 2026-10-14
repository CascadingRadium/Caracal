#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/common/mpc/session.hpp"
#include "src/common/mpc/shared_pairs.hpp"

namespace caracal::common::mpc {

struct SecureMinOptions {
  std::size_t bits = kDefaultShareBits;
  std::size_t compare_radix = 4;
};

[[nodiscard]] SharedPairs SecureBinMin(Session& session,
                                       const SharedPairs& mine,
                                       std::size_t num_bins,
                                       const SecureMinOptions& options = {});

[[nodiscard]] SharedPairs ApproxTopK(Session& session, const SharedPairs& mine,
                                     std::size_t k, std::size_t num_bins,
                                     const SecureMinOptions& options = {});

[[nodiscard]] std::vector<std::uint32_t> RevealTo(
    Session& session, std::span<const std::uint32_t> shares,
    std::size_t receiver_rank, std::size_t bits = kDefaultShareBits);

}  // namespace caracal::common::mpc
