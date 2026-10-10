#pragma once

#include <cstddef>
#include <cstdint>
#include <stdfloat>
#include <vector>

namespace caracal::utils {

inline constexpr std::uint64_t kDefaultRandomSeed = 42;

// Returns `num_vecs * dims` float32 values, uniform in [0, 1), laid out
// row-major (row i is values [i * dims, (i + 1) * dims)). Deterministic for a
// given (dims, num_vecs, seed). Pass the result to
// index::Corpus::CreateTemp(dims, ...).
//
// Throws std::invalid_argument if dims or num_vecs is zero, and
// std::length_error if dims * num_vecs overflows std::size_t.
[[nodiscard]] std::vector<std::float32_t> UniformTable(
    std::size_t dims, std::size_t num_vecs,
    std::uint64_t seed = kDefaultRandomSeed);

}  // namespace caracal::utils
