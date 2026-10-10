#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "src/utils/random.hpp"

namespace caracal::demo {

void GenerateCorpus(const std::filesystem::path& out, std::size_t dims,
                    std::size_t num_vecs,
                    std::uint64_t seed = utils::kDefaultRandomSeed);

}  // namespace caracal::demo
