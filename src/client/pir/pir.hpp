#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/client/he/he.hpp"
#include "src/common/pir/pir_params.hpp"

namespace caracal::client::pir {

class PirClient {
 public:
  PirClient(common::pir::PirParams params, client::he::HeClient& layer0,
            client::he::HeClient& layer1);

  [[nodiscard]] const common::pir::PirParams& params() const noexcept {
    return params_;
  }
  [[nodiscard]] std::array<std::vector<std::uint8_t>, 2> GaloisKeysBytes();
  [[nodiscard]] common::pir::EncodedSelector EncodeSelector(
      std::size_t index) const;
  [[nodiscard]] std::vector<std::uint32_t> DecodeReply(
      const common::pir::Reply& reply);
  [[nodiscard]] common::pir::Reply LoadReply(
      std::span<const std::vector<std::uint8_t>> bytes) const;

 private:
  common::pir::PirParams params_;
  std::array<std::size_t, 2> grid_;
  std::array<client::he::HeClient*, 2> he_;
};

}  // namespace caracal::client::pir
