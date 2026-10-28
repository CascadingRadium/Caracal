#pragma once

#include <filesystem>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"

namespace caracal::server::testing {

struct IndexContents {
  std::vector<index::Cluster> clusters;
  index::Corpus corpus;
};

[[nodiscard]] IndexContents ReadIndexContents(
    const std::filesystem::path& path);

}  // namespace caracal::server::testing
