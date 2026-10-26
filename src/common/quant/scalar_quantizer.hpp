#pragma once

#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/common/quant/quantizer.hpp"

namespace caracal::common::quant {

class ScalarQuantizer final : public Quantizer {
 public:
  ScalarQuantizer() = default;
  ScalarQuantizer(const ScalarQuantizer&) = delete;
  ScalarQuantizer& operator=(const ScalarQuantizer&) = delete;
  ScalarQuantizer(ScalarQuantizer&&) = delete;
  ScalarQuantizer& operator=(ScalarQuantizer&&) = delete;
  ~ScalarQuantizer() override = default;

  [[nodiscard]] std::vector<std::uint32_t> Quantize(
      std::span<const std::float32_t> values) const override;
};

}  // namespace caracal::common::quant
