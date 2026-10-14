#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/common/mpc/secure_topk.hpp"
#include "src/common/mpc/session.hpp"

namespace caracal::common::mpc {

inline constexpr std::uint32_t kDistanceOffset = 2;

struct ServerPointShares {
  std::size_t dims = 0;
  std::vector<std::uint32_t> messages;
  std::vector<std::uint32_t> low;
  std::vector<std::uint32_t> msb;
  std::vector<std::uint32_t> coordinate_rows;
};

class PointDistances {
 public:
  PointDistances(Session& session, std::size_t dims);

  [[nodiscard]] static ServerPointShares PrepareServer(
      std::span<const std::uint32_t> pir_shares, std::size_t dims);
  [[nodiscard]] SharedPairs Client(
      std::span<const std::uint32_t> pir_shares,
      std::span<const std::uint32_t> query,
      std::span<const std::uint32_t> inner_products);
  [[nodiscard]] SharedPairs Server(
      const ServerPointShares& prepared,
      std::span<const std::uint32_t> inner_products);

 private:
  Session& session_;
  std::size_t dims_;
};

}  // namespace caracal::common::mpc
