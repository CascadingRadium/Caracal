#pragma once

#include <span>
#include <stdfloat>

namespace caracal::utils {

[[nodiscard]] std::float32_t L2Squared(std::span<const std::float32_t> a,
                                       std::span<const std::float32_t> b);

}  // namespace caracal::utils
