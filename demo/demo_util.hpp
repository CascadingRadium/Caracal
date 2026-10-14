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
inline std::filesystem::path ResolveRelative(std::filesystem::path path) {
  if (path.is_relative()) {
    if (const char* dir = std::getenv("BUILD_WORKING_DIRECTORY")) {
      path = std::filesystem::path(dir) / path;
    }
  }
  return path;
}

inline std::filesystem::path ResolvePath(int argc, char** argv) {
  return ResolveRelative(argc > 1 ? argv[1] : kDefaultIndexPath);
}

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

inline void Banner(const char* title) {
  static std::mutex mu;
  std::lock_guard lock(mu);
  std::printf("\n==== %s ", title);
  for (std::size_t i = std::char_traits<char>::length(title); i < 66; ++i) {
    std::putchar('=');
  }
  std::printf("\n");
  std::fflush(stdout);
}

template <typename... Args>
bool Check(bool ok, const char* format, Args... args) {
  Log(ok ? "PASS" : "FAIL", format, args...);
  return ok;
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
