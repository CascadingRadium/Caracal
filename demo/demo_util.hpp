// Small helpers shared by the demo binaries.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>

namespace caracal::demo {

inline constexpr const char* kDefaultIndexPath = "/tmp/caracal_demo/index.bin";

// `bazel run` starts binaries inside the runfiles tree, so a relative path is
// resolved against the directory `bazel run` was invoked from instead.
inline std::filesystem::path ResolveRelative(std::filesystem::path path) {
  if (path.is_relative()) {
    if (const char* dir = std::getenv("BUILD_WORKING_DIRECTORY")) {
      path = std::filesystem::path(dir) / path;
    }
  }
  return path;
}

// The index path: argv[1], or kDefaultIndexPath.
inline std::filesystem::path ResolvePath(int argc, char** argv) {
  return ResolveRelative(argc > 1 ? argv[1] : kDefaultIndexPath);
}

// Resident memory of this process in MB, from /proc (Linux), or -1.
inline double ResidentMb() {
  std::ifstream status("/proc/self/status");
  std::string key;
  while (status >> key) {
    if (key == "VmRSS:") {
      double kb = 0;
      status >> kb;
      return kb / 1024.0;
    }
    status.ignore(1 << 20, '\n');
  }
  return -1.0;
}

// printf that prefixes `who` and holds a lock, so lines from different
// threads never interleave mid-line.
template <typename... Args>
void Log(const char* who, const char* format, Args... args) {
  static std::mutex mu;
  std::lock_guard lock(mu);
  std::printf("[%-6s] ", who);
  if constexpr (sizeof...(args) == 0) {
    std::fputs(format, stdout);
  } else {
    std::printf(format, args...);
  }
  std::fflush(stdout);
}

class Stopwatch {
 public:
  double Seconds() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start_)
        .count();
  }

 private:
  std::chrono::steady_clock::time_point start_ =
      std::chrono::steady_clock::now();
};

}  // namespace caracal::demo
