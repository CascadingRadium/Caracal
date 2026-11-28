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
using caracal::server::index::Mutation;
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

struct Change {
  Mutation op;
  std::uint32_t id;
  std::vector<float> row;
};

std::filesystem::path Mutations(const char* name,
                                const std::vector<Change>& changes) {
  const auto path = TempDir() / name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  for (const auto& change : changes) {
    const auto op = static_cast<std::uint32_t>(change.op);
    out.write(reinterpret_cast<const char*>(&op), sizeof(op));
    out.write(reinterpret_cast<const char*>(&change.id), sizeof(change.id));
    out.write(reinterpret_cast<const char*>(change.row.data()),
              static_cast<std::streamsize>(change.row.size() * sizeof(float)));
  }
  return path;
}

void TestImportsWholeFile() {
  const auto path = Fvecs("whole.fvecs", {{1, 2, 3}, {4, 5, 6}, {-7, 8.5, 9}});
  const auto corpus = Import(path, 3 * RecordBytes(3));
  EXPECT(corpus.size() == 3 && corpus.dims() == 3);
  EXPECT(corpus.vector(2)[0] == -7.0F32 && corpus.vector(2)[1] == 8.5F32);
  EXPECT(corpus.vector(0)[0] == 1.0F32 && corpus.vector(1)[2] == 6.0F32);
  EXPECT(std::filesystem::file_size(path) == 3 * RecordBytes(3));
}

void TestStopsAtEnd() {
  const auto path = Fvecs("prefix.fvecs", {{1, 2}, {3, 4}, {5, 6}, {7, 8}});
  const auto corpus = Import(path, 2 * RecordBytes(2));
  EXPECT(corpus.size() == 2);
  EXPECT(corpus.vector(1)[1] == 4.0F32);
}

void TestRejectsBadInput() {
  const auto mixed = Fvecs("mixed.fvecs", {{1, 2}, {3, 4, 5}});
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(mixed, RecordBytes(2) + RecordBytes(3)); }));
  const auto rows = Fvecs("rows.fvecs", {{1, 2}, {3, 4}});
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(rows, RecordBytes(2) + 3); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(rows, 3 * RecordBytes(2)); }));
  EXPECT(Throws<std::invalid_argument>([&] { (void)Import(rows, 0); }));
  EXPECT(Throws<std::runtime_error>(
      [&] { (void)Import(TempDir() / "missing.fvecs", 8); }));
}

}  // namespace

void TestReplaysMutations() {
  const auto log = Fvecs("base.fvecs", {{1, 1}, {2, 2}, {3, 3}, {4, 4}});
  const auto end = 4 * RecordBytes(2);
  const std::vector<Change> changes = {
      {Mutation::kDelete, 1, {}},     {Mutation::kUpdate, 2, {9, 9}},
      {Mutation::kUpdate, 1, {7, 7}}, {Mutation::kDelete, 3, {}},
      {Mutation::kUpdate, 3, {5, 5}}, {Mutation::kDelete, 0, {}},
  };
  const auto path = Mutations("changes.log", changes);
  const auto all = std::filesystem::file_size(path);

  const auto merged = Import(log, end, path, all);
  EXPECT(merged.size() == 4 && merged.dims() == 2);
  EXPECT((std::vector<std::uint32_t>(merged.live_ids().begin(),
                                     merged.live_ids().end()) ==
          std::vector<std::uint32_t>{1, 2, 3}));
  EXPECT(Throws<std::out_of_range>([&] { (void)merged.vector(0); }));
  EXPECT(merged.vector(1)[0] == 7.0F32);
  EXPECT(merged.vector(2)[1] == 9.0F32);
  EXPECT(merged.vector(3)[0] == 5.0F32);

  const auto prefix = Import(log, end, path, 8 + 8 + 2 * sizeof(float));
  EXPECT(prefix.live_ids().size() == 3);
  EXPECT(Throws<std::out_of_range>([&] { (void)prefix.vector(1); }));
  EXPECT(prefix.vector(2)[0] == 9.0F32 && prefix.vector(3)[0] == 4.0F32);

  const auto untouched = Import(log, end, path, 0);
  EXPECT(untouched.live_ids().size() == 4 && untouched.vector(1)[0] == 2.0F32);

  const auto gone = Mutations("gone.log", {{Mutation::kDelete, 0, {}},
                                           {Mutation::kDelete, 1, {}},
                                           {Mutation::kDelete, 2, {}},
                                           {Mutation::kDelete, 3, {}}});
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(log, end, gone, std::filesystem::file_size(gone)); }));
  const auto stray = Mutations("stray.log", {{Mutation::kDelete, 4, {}}});
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)Import(log, end, stray, 8); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)Import(log, end, path, all - 1); }));
}

int main() {
  TestImportsWholeFile();
  TestStopsAtEnd();
  TestRejectsBadInput();
  TestReplaysMutations();
  std::puts("import_test: all checks passed");
  return 0;
}
