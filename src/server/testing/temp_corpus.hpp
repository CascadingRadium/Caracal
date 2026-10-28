#pragma once

#include <cstddef>
#include <span>
#include <stdfloat>

#include "src/server/index/corpus.hpp"

namespace caracal::server::testing {

[[nodiscard]] index::Corpus TempCorpus(std::size_t dims,
                                       std::span<const std::float32_t> values);

}  // namespace caracal::server::testing
