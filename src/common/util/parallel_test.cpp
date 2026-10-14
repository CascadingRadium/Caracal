#include "src/common/util/parallel.hpp"

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::util::ParallelFor;

void TestRunsEveryIndexOnce() {
  for (const std::size_t workers : {1UL, 2UL, 4UL, 64UL}) {
    std::vector<std::atomic<int>> runs(37);
    ParallelFor(runs.size(), workers, [&](std::size_t i) { ++runs[i]; });
    for (const auto& r : runs) {
      CHECK(r.load() == 1);
    }
  }
  ParallelFor(0, 4, [](std::size_t) { std::exit(1); });  // nothing to run
}

void TestUsesSeveralThreads() {
  std::mutex mu;
  std::set<std::thread::id> seen;
  std::atomic<int> waiting{0};
  const std::size_t n = std::thread::hardware_concurrency() == 1 ? 1 : 2;
  ParallelFor(2, 2, [&](std::size_t) {
    {
      std::lock_guard lock(mu);
      seen.insert(std::this_thread::get_id());
    }
    // Both items wait for each other, so they must run at the same time.
    ++waiting;
    while (waiting.load() < static_cast<int>(n)) {
      std::this_thread::yield();
    }
  });
  CHECK(seen.size() == n);
}

std::size_t ThreadsUsed(std::size_t count, std::size_t workers) {
  std::mutex mu;
  std::set<std::thread::id> seen;
  ParallelFor(count, workers, [&](std::size_t) {
    std::lock_guard lock(mu);
    seen.insert(std::this_thread::get_id());
  });
  return seen.size();
}

void TestWorkerCount() {
  CHECK(ThreadsUsed(10, 4) <= 4);
  CHECK(ThreadsUsed(3, 8) <= 3);
  CHECK(ThreadsUsed(10, 1) == 1);
}

void TestRethrowsFirstError() {
  bool caught = false;
  try {
    ParallelFor(100, 4, [](std::size_t i) {
      if (i == 7) {
        throw std::out_of_range("seven");
      }
    });
  } catch (const std::out_of_range&) {
    caught = true;
  }
  CHECK(caught);

  caught = false;
  try {
    ParallelFor(1, 0, [](std::size_t) {});
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  CHECK(caught);
}

}  // namespace

int main() {
  TestRunsEveryIndexOnce();
  TestUsesSeveralThreads();
  TestWorkerCount();
  TestRethrowsFirstError();
  std::puts("parallel_test: all checks passed");
  return 0;
}
