#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>

// Reader for the TEXMEX .fvecs format (SIFT-1M, GIST-1M)
namespace caracal::demo {

std::size_t ImportFvecs(
    const std::filesystem::path& fvecs, const std::filesystem::path& out,
    std::size_t max_rows = std::numeric_limits<std::size_t>::max(),
    float scale = 1.0F);

}  // namespace caracal::demo
