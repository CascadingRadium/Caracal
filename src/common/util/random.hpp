#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <random>
#include <stdfloat>
#include <vector>

namespace caracal::common::util {

inline constexpr std::uint64_t kDefaultRandomSeed = 42;

[[nodiscard]] std::vector<std::float32_t> UniformTable(
    std::size_t dims, std::size_t num_vecs,
    std::uint64_t seed = kDefaultRandomSeed);

struct SeededRng {
  explicit SeededRng(std::uint64_t seed) : rng(seed) {}
  std::mutex mu;
  std::mt19937_64 rng;
};

}  // namespace caracal::common::util
