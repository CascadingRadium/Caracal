#include "demo/fvecs/fvecs.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "src/common/io/read_io.hpp"
#include "src/server/index/corpus.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::common::io::ReadIO;
using caracal::common::io::ReadMode;
using caracal::demo::ImportFvecs;
using caracal::server::index::Corpus;

std::filesystem::path TempPath(const char* name) {
  return caracal::testing::TempDir() / name;
}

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

Corpus Convert(const std::filesystem::path& fvecs, const char* out,
               std::size_t max_rows = std::numeric_limits<std::size_t>::max(),
               float scale = 1.0F) {
  const auto path = TempPath(out);
  const std::size_t dims = ImportFvecs(fvecs, path, max_rows, scale);
  return Corpus(ReadIO(path, ReadMode::kMap), dims);
}

void TestConvertsAllAndPrefix() {
  const auto path = TempPath("small.fvecs");
  WriteFvecs(path, 3, 4);
  const Corpus all = Convert(path, "small_all.bin");
  EXPECT(all.dims() == 3 && all.size() == 4);
  EXPECT(all.vector(2)[1] == 21.0F32);

  const Corpus two = Convert(path, "small_two.bin", 2, 0.5F);
  EXPECT(two.size() == 2);
  EXPECT(two.vector(1)[2] == 6.0F32);
}

void TestRejectsBadFiles() {
  const auto out = TempPath("bad_out.bin");
  EXPECT(Throws<std::runtime_error>(
      [&] { (void)ImportFvecs(TempPath("missing.fvecs"), out); }));

  const auto truncated = TempPath("truncated.fvecs");
  WriteFvecs(truncated, 4, 2);
  std::filesystem::resize_file(truncated,
                               std::filesystem::file_size(truncated) - 3);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)ImportFvecs(truncated, out); }));
  EXPECT(!std::filesystem::exists(out));

  const auto mixed = TempPath("mixed.fvecs");
  WriteFvecs(mixed, 2, 1);
  {
    std::ofstream f(mixed, std::ios::binary | std::ios::app);
    const std::int32_t d = 3;
    const float v[3] = {1, 2, 3};
    f.write(reinterpret_cast<const char*>(&d), sizeof(d));
    f.write(reinterpret_cast<const char*>(v), sizeof(v));
  }
  EXPECT(Throws<std::invalid_argument>([&] { (void)ImportFvecs(mixed, out); }));

  const auto empty = TempPath("empty.fvecs");
  std::ofstream(empty, std::ios::binary).close();
  EXPECT(Throws<std::invalid_argument>([&] { (void)ImportFvecs(empty, out); }));
  EXPECT(!std::filesystem::exists(out));
}

}  // namespace

int main() {
  TestConvertsAllAndPrefix();
  TestRejectsBadFiles();
  std::puts("fvecs_test: all checks passed");
  return 0;
}
