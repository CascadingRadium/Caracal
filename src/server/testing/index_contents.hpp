#pragma once

#include <filesystem>
#include <optional>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/list_buckets.hpp"

namespace caracal::server::testing {

struct IndexContents {
  std::vector<index::Cluster> clusters;
  std::optional<index::ListBuckets> buckets;
  index::Corpus corpus;
};

[[nodiscard]] IndexContents ReadIndexContents(
    const std::filesystem::path& path);

}  // namespace caracal::server::testing
