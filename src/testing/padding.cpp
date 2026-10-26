#include "src/testing/padding.hpp"

#include "src/common/pir/pack_layout.hpp"
#include "src/common/quant/quantizer.hpp"

namespace caracal::testing {

std::uint32_t PaddingValue(std::size_t pos, std::size_t dims) {
  using common::pir::PadValue;
  if (pos < dims) {
    return PadValue(0);
  }
  if (pos < dims + common::pir::kIdBytes) {
    return PadValue(0xFF);
  }
  const std::uint64_t norm = common::quant::MaxQuantizedDistance(dims);
  return PadValue(static_cast<std::uint32_t>(
      (norm >> (8 * (dims + common::pir::kIdBytes + common::pir::kNormBytes -
                     1 - pos))) &
      0xFF));
}

}  // namespace caracal::testing
