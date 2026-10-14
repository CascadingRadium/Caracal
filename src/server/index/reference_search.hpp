#pragma once

#include <vector>

#include "src/server/index/index.hpp"
#include "src/server/query/query.hpp"

namespace caracal::server::index {

[[nodiscard]] std::vector<Neighbor> ReferenceSearch(const Index& index,
                                                    const query::Query& query);

}  // namespace caracal::server::index
