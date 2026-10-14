#pragma once

#include <cstddef>
#include <functional>

namespace caracal::common::util {

void ParallelFor(std::size_t count, std::size_t workers,
                 const std::function<void(std::size_t)>& fn);

}  // namespace caracal::common::util
