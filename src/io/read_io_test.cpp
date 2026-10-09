// SPDX-License-Identifier: Apache-2.0
#include "src/io/read_io.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/io/write_io.hpp"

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

constexpr ReadMode kModes[] = {ReadMode::kCopy, ReadMode::kMap};

std::vector<std::uint8_t> Pattern(std::size_t n) {
  std::vector<std::uint8_t> bytes(n);
  for (std::size_t i = 0; i < n; ++i) {
    bytes[i] = static_cast<std::uint8_t>(i * 13 + 5);
  }
  return bytes;
}

void TestContentsInBothModes() {
  const auto path = TempDir() / "read.bin";
  const auto bytes = Pattern(100'000);
  WriteIO::Write(path, bytes);

  for (const ReadMode mode : kModes) {
    const ReadIO file(path, mode);
    CHECK(file.mapped() == (mode == ReadMode::kMap));
    CHECK(file.size() == bytes.size());
    const auto got = file.bytes();
    CHECK(std::vector<std::uint8_t>(got.begin(), got.end()) == bytes);
    if (file.mapped()) {
      // Page-aligned, so any 4-byte field at a 4-byte offset is aligned too.
      CHECK(reinterpret_cast<std::uintptr_t>(got.data()) % 4096 == 0);
    }
  }
}

void TestEmptyFile() {
  const auto path = TempDir() / "read_empty.bin";
  WriteIO::Write(path, std::vector<std::uint8_t>{});
  for (const ReadMode mode : kModes) {
    const ReadIO file(path, mode);
    CHECK(file.size() == 0);
    CHECK(file.bytes().empty());
  }
}

void TestMoveTransfersBytes() {
  const auto path = TempDir() / "read_move.bin";
  WriteIO::Write(path, std::vector<std::uint8_t>{1, 2, 3});
  for (const ReadMode mode : kModes) {
    ReadIO a(path, mode);
    ReadIO b = std::move(a);
    CHECK(a.size() == 0);
    CHECK(a.bytes().empty());
    CHECK(b.size() == 3);
    CHECK(b.bytes()[2] == 3);

    ReadIO c(path, mode);
    c = std::move(b);
    CHECK(b.size() == 0);
    CHECK(c.size() == 3);
    CHECK(c.bytes()[0] == 1);
  }
}

void TestMissingFileThrows() {
  for (const ReadMode mode : kModes) {
    bool threw = false;
    try {
      ReadIO file(TempDir() / "does_not_exist.bin", mode);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }
}

}  // namespace

int main() {
  TestContentsInBothModes();
  TestEmptyFile();
  TestMoveTransfersBytes();
  TestMissingFileThrows();
  std::puts("read_io_test: all checks passed");
  return 0;
}
