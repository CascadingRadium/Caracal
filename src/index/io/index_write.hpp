#pragma once

#include <filesystem>
#include <span>

#include "src/index/cluster.hpp"
#include "src/index/corpus.hpp"

namespace caracal::index {

void WriteIndex(const std::filesystem::path& path,
                std::span<const Cluster> clusters, const Corpus& corpus);

}  // namespace caracal::index
