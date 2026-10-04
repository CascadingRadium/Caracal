// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <filesystem>
#include <limits>

#include "src/data/vector_table.hpp"

// Reader for the TEXMEX .fvecs format (SIFT-1M, GIST-1M, ...): a sequence of
// records, each a little-endian int32 dimension d followed by d float32
// values. All records of a file have the same d.
namespace caracal::data {

// Reads the first `max_rows` vectors of `path` (all of them by default) and
// multiplies every value by `scale`. SIFT values are integers in [0, 255],
// so scale = 1/255 maps them into [0, 1], where utils::Quantize8 gives the
// original integers back exactly.
//
// Throws std::runtime_error if the file cannot be read, std::invalid_argument
// if it is not valid .fvecs (bad or inconsistent dimension, truncated
// record, no vectors).
[[nodiscard]] VectorTable ReadFvecs(
    const std::filesystem::path& path,
    std::size_t max_rows = std::numeric_limits<std::size_t>::max(),
    float scale = 1.0F);

}  // namespace caracal::data
