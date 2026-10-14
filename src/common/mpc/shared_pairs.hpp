#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace caracal::common::mpc {

inline constexpr std::size_t kDefaultShareBits = 24;

struct SharedPairs {
  std::vector<std::uint32_t> values;
  std::vector<std::uint32_t> ids;
};

}  // namespace caracal::common::mpc
