#include "src/common/util/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace caracal::common::util {

void ParallelFor(std::size_t count, std::size_t workers,
                 const std::function<void(std::size_t)>& fn) {
  if (workers == 0) {
    throw std::invalid_argument("ParallelFor: workers must be > 0");
  }
  std::atomic<bool> failed{false};
  std::mutex mu;
  std::exception_ptr first_error;
  std::size_t n = std::min(workers, count);
  if (const std::size_t hw = std::thread::hardware_concurrency(); hw > 0) {
    n = std::min(n, hw);
  }
  const int threads = static_cast<int>(std::max<std::size_t>(n, 1));
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
  for (std::size_t i = 0; i < count; ++i) {
    if (failed.load(std::memory_order_relaxed)) {
      continue;
    }
    try {
      fn(i);
    } catch (...) {
      std::lock_guard lock(mu);
      if (!first_error) {
        first_error = std::current_exception();
      }
      failed.store(true, std::memory_order_relaxed);
    }
  }
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

}  // namespace caracal::common::util
