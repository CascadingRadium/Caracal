#pragma once

#include <filesystem>
#include <span>

#include "src/index/cluster.hpp"
#include "src/index/corpus.hpp"

namespace caracal::index {

// Writes an index file (the format is in index_format.hpp) for `clusters` and
// the vectors they index: builds the bytes and hands them to an io::WriteIO,
// which replaces any file at `path` atomically. Index only reads.
//
// The clusters' members must partition the corpus's vectors (every ID
// 0 .. corpus.size()-1 in exactly one list). Throws std::invalid_argument if
// `clusters` is empty, any centroid's dimension differs from the corpus's, or
// the members do not partition the vectors; std::length_error if NC, N or D
// does not fit in uint32; and std::runtime_error if the file cannot be
// written.
void WriteIndex(const std::filesystem::path& path,
                std::span<const Cluster> clusters, const Corpus& corpus);

}  // namespace caracal::index
