#pragma once

#include <cstddef>
#include <functional>

namespace caracal::common::util {

// The number of threads ParallelFor(count, workers, ...) runs on: `workers`,
// lowered to `count` and to the machine's hardware threads, and at least 1.
[[nodiscard]] std::size_t EffectiveWorkers(std::size_t count,
                                           std::size_t workers);

// A worker pool over [0, count): runs fn(i) once for every i on
// EffectiveWorkers(count, workers) threads (the caller's thread is one of
// them). Each worker takes the next unclaimed index, so uneven items balance
// out. Blocks until every call returns. If a call throws, indices not yet
// claimed are skipped and the first exception is rethrown here.
// Throws std::invalid_argument if workers is 0.
void ParallelFor(std::size_t count, std::size_t workers,
                 const std::function<void(std::size_t)>& fn);

}  // namespace caracal::common::util
