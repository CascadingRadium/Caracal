// SPDX-License-Identifier: Apache-2.0
#include "src/io/mapped_file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/io/io.hpp"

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
using caracal::io::MappedFile;

std::filesystem::path TempDir() {
  const char* dir = std::getenv("TEST_TMPDIR");
  return dir != nullptr ? std::filesystem::path(dir)
                        : std::filesystem::temp_directory_path();
}

void TestMapsFileContents() {
  const auto path = TempDir() / "mapped.bin";
  std::vector<std::uint8_t> bytes(100'000);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(i * 13 + 5);
  }
  IO::Write(path, bytes);

  const MappedFile file(path);
  CHECK(file.size() == bytes.size());
  const auto mapped = file.bytes();
  CHECK(std::vector<std::uint8_t>(mapped.begin(), mapped.end()) == bytes);
  // Page-aligned, so any 4-byte field at a 4-byte offset is aligned too.
  CHECK(reinterpret_cast<std::uintptr_t>(mapped.data()) % 4096 == 0);
}

void TestEmptyFile() {
  const auto path = TempDir() / "mapped_empty.bin";
  IO::Write(path, std::vector<std::uint8_t>{});
  const MappedFile file(path);
  CHECK(file.size() == 0);
  CHECK(file.bytes().empty());
}

void TestMoveTransfersMapping() {
  const auto path = TempDir() / "mapped_move.bin";
  IO::Write(path, std::vector<std::uint8_t>{1, 2, 3});
  MappedFile a(path);
  MappedFile b = std::move(a);
  CHECK(a.size() == 0);
  CHECK(a.bytes().empty());
  CHECK(b.size() == 3);
  CHECK(b.bytes()[2] == 3);
}

void TestMissingFileThrows() {
  bool threw = false;
  try {
    MappedFile file(TempDir() / "does_not_exist.bin");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  TestMapsFileContents();
  TestEmptyFile();
  TestMoveTransfersMapping();
  TestMissingFileThrows();
  std::puts("mapped_file_test: all checks passed");
  return 0;
}
