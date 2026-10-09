// SPDX-License-Identifier: Apache-2.0
#include "src/io/write_io.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/io/read_io.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::io::ReadIO;
using caracal::io::ReadMode;
using caracal::io::WriteIO;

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
  WriteIO::Write(path, bytes);
  CHECK(std::filesystem::file_size(path) == bytes.size());
  const ReadIO file(path);
  CHECK(std::vector<std::uint8_t>(file.bytes().begin(), file.bytes().end()) ==
        bytes);

  auto tmp = path;
  tmp += ".tmp";
  CHECK(!std::filesystem::exists(tmp));  // temporary renamed away
}

void TestOverwriteReplacesContents() {
  const auto path = TempDir() / "overwrite.bin";
  WriteIO::Write(path, std::vector<std::uint8_t>(500, 1));
  WriteIO::Write(path, std::vector<std::uint8_t>{9, 8, 7});
  const ReadIO file(path);
  CHECK(file.size() == 3);
  CHECK(file.bytes()[0] == 9 && file.bytes()[2] == 7);
}

void TestEmptyFile() {
  const auto path = TempDir() / "empty.bin";
  WriteIO::Write(path, std::vector<std::uint8_t>{});
  CHECK(std::filesystem::exists(path));
  CHECK(std::filesystem::file_size(path) == 0);
}

void TestMissingDirectoryThrows() {
  bool threw = false;
  try {
    WriteIO::Write(TempDir() / "no_such_dir" / "x.bin",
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
  TestMissingDirectoryThrows();
  std::puts("write_io_test: all checks passed");
  return 0;
}
