#pragma once

#include <cstdint>
#include <filesystem>

#include "src/server/index/corpus.hpp"

namespace caracal::server::index {

[[nodiscard]] Corpus Import(const std::filesystem::path& fvecs,
                            std::uint64_t end,
                            const std::filesystem::path& scratch);

}  // namespace caracal::server::index
