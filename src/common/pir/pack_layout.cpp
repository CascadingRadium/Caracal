#include "src/common/pir/pack_layout.hpp"

#include <stdexcept>

namespace caracal::common::pir {

std::size_t PackedPointValues(std::size_t dims) {
  return dims + kIdBytes + kNormBytes;
}

std::size_t PointsPerPlaintext(std::size_t dims) {
  if (dims == 0 || dims > kMaxDims) {
    throw std::invalid_argument(
        "pack_layout: dims must be in [1, 4089] (kMaxDims); a point must fit "
        "in one PIR plaintext");
  }
  return kPirPolyDegree / PackedPointValues(dims);
}

std::uint32_t PadValue(std::uint32_t byte) {
  if (byte > 0xFF) {
    throw std::invalid_argument("pack_layout: PadValue takes one byte");
  }
  return (byte << kPadBits) | kPadPattern;
}

}  // namespace caracal::common::pir
