#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/server/index/list_buckets.hpp"

namespace caracal::server::index {

struct PirSection {
  std::size_t element_coeffs = 0;
  std::size_t poly_degree = 0;
  std::vector<std::uint64_t> moduli;
  std::span<const std::uint64_t> words;
};

struct ParsedIndex {
  std::vector<Cluster> clusters;
  std::optional<ListBuckets> buckets;
  std::size_t dims = 0;
  std::size_t vectors_offset = 0;
  std::span<const std::uint32_t> ids;
  PirSection pir;
};

[[nodiscard]] ParsedIndex ReadIndex(std::span<const std::uint8_t> bytes);

}  // namespace caracal::server::index
