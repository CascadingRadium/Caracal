#pragma once

#include <filesystem>
#include <span>

#include "src/common/quant/quantizer.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"

namespace caracal::server::index {

void WriteIndex(const std::filesystem::path& path,
                std::span<const Cluster> clusters, const Corpus& corpus,
                const common::quant::Quantizer& quantizer);

}  // namespace caracal::server::index
