#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/server/index/cluster.hpp"

namespace caracal::server::index {

// The PIR database of a serialized index (src/server/index/io/
// index_format.hpp), as stored. `words` views the bytes it was read from.
struct PirSection {
  // Values per list; 0 if the index has no PIR database (then the rest is
  // empty).
  std::size_t element_coeffs = 0;
  std::size_t poly_degree = 0;
  std::vector<std::uint64_t> moduli;
  std::span<const std::uint64_t> words;
};

[[nodiscard]] std::vector<Cluster> ReadClusters(
    std::span<const std::uint8_t> bytes);
[[nodiscard]] std::size_t VectorsDims(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::size_t VectorsOffset(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::span<const std::uint32_t> VectorIDs(
    std::span<const std::uint8_t> bytes);
// Throws std::invalid_argument if the words are not 8-byte aligned in memory.
[[nodiscard]] PirSection ReadPirSection(std::span<const std::uint8_t> bytes);

}  // namespace caracal::server::index
