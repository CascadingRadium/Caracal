#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "src/server/index/corpus.hpp"

namespace caracal::server::index {

enum class Mutation : std::uint32_t { kDelete = 0, kUpdate = 1 };

inline constexpr std::size_t kMutationHeaderBytes = 2 * sizeof(std::uint32_t);

[[nodiscard]] Corpus Import(const std::filesystem::path& fvecs,
                            std::uint64_t end);
[[nodiscard]] Corpus Import(const std::filesystem::path& fvecs,
                            std::uint64_t end,
                            const std::filesystem::path& mutations,
                            std::uint64_t mutations_end);

}  // namespace caracal::server::index
