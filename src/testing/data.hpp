#pragma once

#include <cstddef>
#include <cstdint>
#include <stdfloat>
#include <vector>

namespace caracal::testing {

[[nodiscard]] std::vector<std::float32_t> UniformTable(std::size_t dims,
                                                       std::size_t num_vecs,
                                                       std::uint64_t seed = 42);

}  // namespace caracal::testing
