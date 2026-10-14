#include "src/server/index/pack_layout.hpp"

#include <stdexcept>

namespace caracal::server::index {

std::size_t PackedPointValues(std::size_t dims) {
  return dims + kIdBytes + kNormBytes;
}

std::size_t PointsPerPlaintext(std::size_t dims) {
  if (dims == 0 || dims > kMaxDims) {
    throw std::invalid_argument(
        "pack_layout: dims must be in [1, 4090] (kMaxDims); a point must fit "
        "in one PIR plaintext");
  }
  return common::pir::kPirPolyDegree / PackedPointValues(dims);
}

}  // namespace caracal::server::index
