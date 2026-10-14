#include "src/common/io/read_io.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/io/write_io.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::TempDir;

using caracal::common::io::ReadIO;
using caracal::common::io::ReadMode;
using caracal::common::io::WriteIO;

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
  {
    WriteIO out(path);
    out.Write(bytes);
    out.Close();
  }

  for (const ReadMode mode : kModes) {
    const ReadIO file(path, mode);
    EXPECT(file.mapped() == (mode == ReadMode::kMap));
    EXPECT(file.size() == bytes.size());
    const auto got = file.bytes();
    EXPECT(std::vector<std::uint8_t>(got.begin(), got.end()) == bytes);
    if (file.mapped()) {
      EXPECT(reinterpret_cast<std::uintptr_t>(got.data()) % 4096 == 0);
    }
  }
}

void TestEmptyFile() {
  const auto path = TempDir() / "read_empty.bin";
  {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>{});
    out.Close();
  }
  for (const ReadMode mode : kModes) {
    const ReadIO file(path, mode);
    EXPECT(file.size() == 0);
    EXPECT(file.bytes().empty());
  }
}

void TestMoveTransfersBytes() {
  const auto path = TempDir() / "read_move.bin";
  {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>{1, 2, 3});
    out.Close();
  }
  for (const ReadMode mode : kModes) {
    ReadIO a(path, mode);
    ReadIO b = std::move(a);
    EXPECT(a.size() == 0);
    EXPECT(a.bytes().empty());
    EXPECT(b.size() == 3);
    EXPECT(b.bytes()[2] == 3);

    ReadIO c(path, mode);
    c = std::move(b);
    EXPECT(b.size() == 0);
    EXPECT(c.size() == 3);
    EXPECT(c.bytes()[0] == 1);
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
    EXPECT(threw);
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
