#include "src/common/io/write_io.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/io/read_io.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::io::ReadIO;
using caracal::common::io::ReadMode;
using caracal::common::io::WriteIO;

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
  {
    WriteIO out(path);
    out.Write(bytes);
    out.Close();
  }
  CHECK(std::filesystem::file_size(path) == bytes.size());
  const ReadIO file(path);
  CHECK(std::vector<std::uint8_t>(file.bytes().begin(), file.bytes().end()) ==
        bytes);
}

void TestOverwriteReplacesContents() {
  const auto path = TempDir() / "overwrite.bin";
  {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>(500, 1));
    out.Close();
  }
  {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>{9, 8, 7});
    out.Close();
  }
  const ReadIO file(path);
  CHECK(file.size() == 3);
  CHECK(file.bytes()[0] == 9 && file.bytes()[2] == 7);
}

void TestEmptyFile() {
  const auto path = TempDir() / "empty.bin";
  {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>{});
    out.Close();
  }
  CHECK(std::filesystem::exists(path));
  CHECK(std::filesystem::file_size(path) == 0);
}

void TestMissingDirectoryThrows() {
  bool threw = false;
  try {
    WriteIO out(TempDir() / "no_such_dir" / "x.bin");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

// Several Write calls append in order.
void TestAppends() {
  const auto path = TempDir() / "appends.bin";
  WriteIO out(path);
  out.Write(std::vector<std::uint8_t>{1, 2});
  out.Write(std::vector<std::uint8_t>{3});
  out.Close();
  const ReadIO file(path);
  CHECK(file.size() == 3);
  CHECK(file.bytes()[0] == 1 && file.bytes()[2] == 3);
}

// A WriteIO destroyed without Close leaves no partial file behind.
void TestUnclosedLeavesNothing() {
  const auto path = TempDir() / "unclosed.bin";
  {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>{6, 6, 6});
    CHECK(std::filesystem::exists(path));
  }
  CHECK(!std::filesystem::exists(path));
}

// head + a slice of an open source file, copied in the kernel.
void TestWriteWithCopiedTail() {
  const auto source_path = TempDir() / "copy_source.bin";
  std::vector<std::uint8_t> source(3'000'000);
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<std::uint8_t>(i * 13 + 5);
  }
  {
    WriteIO out(source_path);
    out.Write(source);
    out.Close();
  }
  const ReadIO file(source_path, ReadMode::kMap);
  CHECK(file.fd() >= 0);

  const std::vector<std::uint8_t> head = {1, 2, 3, 4};
  const std::size_t offset = 1000;
  const std::size_t length = 2'500'000;
  const auto path = TempDir() / "copy_dest.bin";
  {
    WriteIO out(path);
    out.Write(head);
    out.CopyFrom(file.fd(), offset, length);
    out.Close();
  }

  std::vector<std::uint8_t> expected = head;
  expected.insert(expected.end(), source.begin() + offset,
                  source.begin() + offset + length);
  const ReadIO out(path);
  CHECK(std::vector<std::uint8_t>(out.bytes().begin(), out.bytes().end()) ==
        expected);
  CHECK(file.size() == source.size());  // the source is untouched
}

void TestCopiedTailPastEndThrows() {
  const auto source_path = TempDir() / "copy_short.bin";
  {
    WriteIO out(source_path);
    out.Write(std::vector<std::uint8_t>(100, 7));
    out.Close();
  }
  const ReadIO file(source_path, ReadMode::kMap);
  const auto path = TempDir() / "copy_short_dest.bin";
  bool threw = false;
  try {
    WriteIO out(path);
    out.Write(std::vector<std::uint8_t>{1});
    out.CopyFrom(file.fd(), 50, 100);
    out.Close();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(!std::filesystem::exists(path));
}

}  // namespace

int main() {
  TestRoundTrip();
  TestOverwriteReplacesContents();
  TestEmptyFile();
  TestMissingDirectoryThrows();
  TestAppends();
  TestUnclosedLeavesNothing();
  TestWriteWithCopiedTail();
  TestCopiedTailPastEndThrows();
  std::puts("write_io_test: all checks passed");
  return 0;
}
