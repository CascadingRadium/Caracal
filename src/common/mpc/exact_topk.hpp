#pragma once

#include <cstddef>

#include "src/common/mpc/session.hpp"
#include "src/common/mpc/shared_pairs.hpp"

namespace caracal::common::mpc {

class ExactTopK {
 public:
  explicit ExactTopK(Session& session, std::size_t bits = kDefaultShareBits);

  [[nodiscard]] SharedPairs Select(const SharedPairs& mine, std::size_t k);

 private:
  Session& session_;
  std::size_t bits_;
};

}  // namespace caracal::common::mpc
