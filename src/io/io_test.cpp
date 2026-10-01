// SPDX-License-Identifier: Apache-2.0
#include "src/io/io.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,         \
                   __LINE__, #cond);                                      \
      std::exit(1);                                                       \
    }                                                                     \
  } while (false)

using caracal::io::IO;

// Bazel gives each test a private scratch directory in TEST_TMPDIR.
std::filesystem::path TempDir() {
  const char* dir = std::getenv("TEST_TMPDIR");
  return dir != nullptr ? std::filesystem::path(dir)
                        : std::filesystem::temp_directory_path();
}

void TestRoundTrip() {
  const auto path = TempDir() / "round_trip.bin";
  std::vector<std::uint8_t> bytes(1'000'000);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(i * 31 + 7);
  }
  IO::Write(path, bytes);
  CHECK(std::filesystem::file_size(path) == bytes.size());
  CHECK(IO::Read(path) == bytes);

  auto tmp = path;
  tmp += ".tmp";
  CHECK(!std::filesystem::exists(tmp));  // temporary renamed away
}

void TestOverwriteReplacesContents() {
  const auto path = TempDir() / "overwrite.bin";
  IO::Write(path, std::vector<std::uint8_t>(500, 1));
  IO::Write(path, std::vector<std::uint8_t>{9, 8, 7});
  CHECK(IO::Read(path) == (std::vector<std::uint8_t>{9, 8, 7}));
}

void TestEmptyFile() {
  const auto path = TempDir() / "empty.bin";
  IO::Write(path, std::vector<std::uint8_t>{});
  CHECK(IO::Read(path).empty());
}

void TestErrors() {
  bool threw = false;
  try {
    (void)IO::Read(TempDir() / "does_not_exist.bin");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    IO::Write(TempDir() / "no_such_dir" / "x.bin",
              std::vector<std::uint8_t>{1});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  TestRoundTrip();
  TestOverwriteReplacesContents();
  TestEmptyFile();
  TestErrors();
  std::puts("io_test: all checks passed");
  return 0;
}
