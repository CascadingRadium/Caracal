#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/common/pir/pir_params.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/pir_database.hpp"

namespace caracal::server::pir {

struct ExpandedSelector {
  std::array<std::vector<seal::Ciphertext>, 2> layers;
};

inline constexpr std::uint32_t kEmptyCell =
    std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint32_t kPaddingCell = kEmptyCell - 1;

struct Answer {
  common::pir::Reply for_client;
  std::vector<std::uint32_t> server_shares;
};

class PirServer {
 public:
  PirServer(common::pir::PirParams params, const server::he::HeServer& layer0,
            const server::he::HeServer& layer1,
            std::span<const std::uint8_t> galois_layer0,
            std::span<const std::uint8_t> galois_layer1);

  [[nodiscard]] const common::pir::PirParams& params() const noexcept {
    return params_;
  }
  [[nodiscard]] ExpandedSelector DecodeSelector(
      const common::pir::EncodedSelector& selector) const;
  [[nodiscard]] Answer Respond(
      const ExpandedSelector& selector, const index::PirDatabase& db,
      std::span<const std::uint32_t> cells,
      const index::PirDatabase* padding = nullptr) const;
  [[nodiscard]] common::pir::EncodedSelector LoadSelector(
      std::span<const std::vector<std::uint8_t>> bytes) const;

 private:
  [[nodiscard]] std::vector<seal::Ciphertext> Expand(
      const seal::Ciphertext& packed, std::size_t count,
      std::size_t layer) const;
  common::pir::PirParams params_;
  std::array<std::size_t, 2> grid_;
  std::array<const server::he::HeServer*, 2> he_;
  std::array<seal::GaloisKeys, 2> galois_;
  std::array<seal::Evaluator, 2> evaluator_;
};

}  // namespace caracal::server::pir
