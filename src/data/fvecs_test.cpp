// SPDX-License-Identifier: Apache-2.0
#include "src/data/fvecs.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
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

using caracal::data::ReadFvecs;

template <typename ExceptionT, typename Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const ExceptionT&) {
    return true;
  }
  return false;
}

std::filesystem::path TempPath(const char* name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return (dir != nullptr ? std::filesystem::path(dir)
                         : std::filesystem::temp_directory_path()) /
         name;
}

// Writes records of `dims` values; record r holds r*10 + j.
void WriteFvecs(const std::filesystem::path& path, std::int32_t dims,
                std::size_t rows) {
  std::ofstream out(path, std::ios::binary);
  for (std::size_t r = 0; r < rows; ++r) {
    out.write(reinterpret_cast<const char*>(&dims), sizeof(dims));
    for (std::int32_t j = 0; j < dims; ++j) {
      const float v = static_cast<float>(r * 10 + j);
      out.write(reinterpret_cast<const char*>(&v), sizeof(v));
    }
  }
}

void TestReadsAllAndPrefix() {
  const auto path = TempPath("small.fvecs");
  WriteFvecs(path, 3, 4);
  const auto all = ReadFvecs(path);
  CHECK(all.size() == 4 && all.dims() == 3);
  CHECK(all.row(2)[1] == 21.0F32);

  const auto two = ReadFvecs(path, 2, 0.5F);
  CHECK(two.size() == 2);
  CHECK(two.row(1)[2] == 6.0F32);  // (10 + 2) * 0.5
}

void TestRejectsBadFiles() {
  CHECK(Throws<std::runtime_error>(
      [] { (void)ReadFvecs(TempPath("missing.fvecs")); }));

  const auto truncated = TempPath("truncated.fvecs");
  WriteFvecs(truncated, 4, 2);
  std::filesystem::resize_file(truncated,
                               std::filesystem::file_size(truncated) - 3);
  CHECK(Throws<std::invalid_argument>([&] { (void)ReadFvecs(truncated); }));

  const auto mixed = TempPath("mixed.fvecs");
  WriteFvecs(mixed, 2, 1);
  {
    std::ofstream out(mixed, std::ios::binary | std::ios::app);
    const std::int32_t d = 3;
    const float v[3] = {1, 2, 3};
    out.write(reinterpret_cast<const char*>(&d), sizeof(d));
    out.write(reinterpret_cast<const char*>(v), sizeof(v));
  }
  CHECK(Throws<std::invalid_argument>([&] { (void)ReadFvecs(mixed); }));

  const auto empty = TempPath("empty.fvecs");
  std::ofstream(empty, std::ios::binary).close();
  CHECK(Throws<std::invalid_argument>([&] { (void)ReadFvecs(empty); }));
}

}  // namespace

int main() {
  TestReadsAllAndPrefix();
  TestRejectsBadFiles();
  std::puts("fvecs_test: all checks passed");
  return 0;
}
