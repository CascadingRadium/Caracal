#include "src/server/index/import.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/testing/check.hpp"

namespace {

using caracal::server::index::Import;
using caracal::testing::TempDir;
using caracal::testing::Throws;

std::filesystem::path Fvecs(const char* name,
                            const std::vector<std::vector<float>>& rows) {
  const auto path = TempDir() / name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  for (const auto& row : rows) {
    const auto d = static_cast<std::int32_t>(row.size());
    out.write(reinterpret_cast<const char*>(&d), sizeof(d));
    out.write(reinterpret_cast<const char*>(row.data()),
              static_cast<std::streamsize>(row.size() * sizeof(float)));
  }
  return path;
}

std::uint64_t RecordBytes(std::size_t dims) {
  return sizeof(std::int32_t) + dims * sizeof(float);
}

void TestImportsWholeFile() {
  const auto path = Fvecs("whole.fvecs", {{1, 2, 3}, {4, 5, 6}, {-7, 8.5, 9}});
  const auto scratch = TempDir() / "whole.corpus";
  const auto corpus = Import(path, 3 * RecordBytes(3), scratch);
  EXPECT(corpus.size() == 3 && corpus.dims() == 3);
  EXPECT(corpus.vector(2)[0] == -7.0F32 && corpus.vector(2)[1] == 8.5F32);
  EXPECT(!std::filesystem::exists(scratch));
}

void TestStopsAtEnd() {
  const auto path = Fvecs("prefix.fvecs", {{1, 2}, {3, 4}, {5, 6}, {7, 8}});
  const auto corpus = Import(path, 2 * RecordBytes(2), TempDir() / "p.corpus");
  EXPECT(corpus.size() == 2);
  EXPECT(corpus.vector(1)[1] == 4.0F32);
}

void TestRejectsBadInput() {
  const auto scratch = TempDir() / "bad.corpus";
  const auto mixed = Fvecs("mixed.fvecs", {{1, 2}, {3, 4, 5}});
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(mixed, RecordBytes(2) + RecordBytes(3), scratch); }));
  const auto rows = Fvecs("rows.fvecs", {{1, 2}, {3, 4}});
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(rows, RecordBytes(2) + 3, scratch); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(rows, 3 * RecordBytes(2), scratch); }));
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)Import(rows, 0, scratch); }));
  EXPECT(Throws<std::runtime_error>(
      [&] { (void)Import(TempDir() / "missing.fvecs", 8, scratch); }));
  EXPECT(!std::filesystem::exists(scratch));
}

}  // namespace

int main() {
  TestImportsWholeFile();
  TestStopsAtEnd();
  TestRejectsBadInput();
  std::puts("import_test: all checks passed");
  return 0;
}
