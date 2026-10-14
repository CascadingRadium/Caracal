#include "src/common/util/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace caracal::common::util {

std::size_t EffectiveWorkers(std::size_t count, std::size_t workers) {
  std::size_t n = std::min(workers, count);
  if (const std::size_t hw = std::thread::hardware_concurrency(); hw > 0) {
    n = std::min(n, hw);
  }
  return std::max<std::size_t>(n, 1);
}

void ParallelFor(std::size_t count, std::size_t workers,
                 const std::function<void(std::size_t)>& fn) {
  if (workers == 0) {
    throw std::invalid_argument("ParallelFor: workers must be > 0");
  }
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex mu;
  std::exception_ptr first_error;

  const auto work = [&] {
    while (!failed.load(std::memory_order_relaxed)) {
      const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) {
        return;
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
  };

  {
    std::vector<std::jthread> threads;
    const std::size_t n = EffectiveWorkers(count, workers);
    threads.reserve(n - 1);
    for (std::size_t t = 1; t < n; ++t) {
      threads.emplace_back(work);
    }
    work();
  }  // joins
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

}  // namespace caracal::common::util
