#include "src/server/store/index_store.hpp"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <thread>
#include <vector>

#include "src/server/index/index.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using caracal::common::pir::LayoutKind;
using caracal::server::index::Index;
using caracal::server::store::IndexConflict;
using caracal::server::store::IndexNotFound;
using caracal::server::store::IndexStore;
using caracal::testing::TempDir;
using caracal::testing::Throws;

constexpr std::size_t kDims = 16;

std::filesystem::path FreshRoot() {
  static int next = 0;
  const auto root = TempDir() / ("store_" + std::to_string(next++));
  std::filesystem::remove_all(root);
  return root;
}

std::vector<std::float32_t> Rows(std::size_t rows, std::uint64_t seed) {
  return caracal::testing::UniformTable(kDims, rows, seed);
}

void TestNames() {
  IndexStore store(FreshRoot());
  const std::vector<std::string> bad_names = {
      "", "../x", "a/b", "a b", ".", std::string(65, 'a')};
  for (const std::string& bad : bad_names) {
    EXPECT(Throws<std::invalid_argument>([&] { store.Create(bad); }));
  }
  store.Create("ok_Name-1");
  store.Create(std::string(64, 'z'));
  EXPECT(Throws<IndexConflict>([&] { store.Create("ok_Name-1"); }));
  EXPECT(Throws<IndexNotFound>([&] { (void)store.IndexFile("missing"); }));
  EXPECT(Throws<IndexNotFound>([&] { store.Delete("missing"); }));
  EXPECT(Throws<IndexNotFound>(
      [&] { (void)store.Ingest("missing", Rows(1, 1), kDims); }));
}

void TestIngestChecks() {
  const auto root = FreshRoot();
  IndexStore store(root);
  store.Create("v");
  EXPECT(std::filesystem::is_directory(root / "v" / "data"));
  EXPECT(std::filesystem::is_directory(root / "v" / "index"));
  const auto rows = Rows(3, 2);
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)store.Ingest("v", rows, 0); }));
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)store.Ingest("v", rows, 5); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Ingest("v", std::vector<std::float32_t>{}, kDims); }));
  auto bad = rows;
  bad[7] = std::numeric_limits<std::float32_t>::quiet_NaN();
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Ingest("v", bad, kDims); }));
  for (const std::float32_t out_of_range :
       {std::numeric_limits<std::float32_t>::infinity(), -0.01F32, 1.01F32}) {
    bad[7] = out_of_range;
    EXPECT(Throws<std::invalid_argument>(
        [&] { (void)store.Ingest("v", bad, kDims); }));
  }
  auto edges = rows;
  edges[0] = 0.0F32;
  edges[1] = 1.0F32;
  EXPECT(store.Ingest("v", edges, kDims) == 3);
  EXPECT(store.Ingest("v", Rows(2, 3), kDims) == 5);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Ingest("v", std::vector<std::float32_t>(8), 8); }));
  EXPECT(std::filesystem::file_size(root / "v" / "data" / "vectors.fvecs") ==
         5 * (4 + 4 * kDims));
  EXPECT(Throws<IndexNotFound>([&] { (void)store.IndexFile("v"); }));
  EXPECT(Throws<IndexNotFound>([&] { (void)store.Rebuild("w"); }));
}

void TestRebuildAndSwap() {
  const auto root = FreshRoot();
  IndexStore store(root);
  store.Create("v");
  EXPECT(Throws<std::invalid_argument>([&] { (void)store.Rebuild("v"); }));
  (void)store.Ingest("v", Rows(2000, 4), kDims);
  const auto first = store.Rebuild("v");
  EXPECT(first.num_vectors == 2000 && first.num_lists > 0);
  const Index old_index(store.IndexFile("v"));
  EXPECT(old_index.shape().num_vectors == 2000);

  (void)store.Ingest("v", Rows(500, 5), kDims);
  const auto second = store.Rebuild("v");
  EXPECT(second.num_vectors == 2500);
  EXPECT(old_index.shape().num_vectors == 2000);
  EXPECT(old_index.centroid(0).size() == kDims);
  EXPECT(Index(store.IndexFile("v")).shape().num_vectors == 2500);
  std::size_t files = 0;
  for (const auto& f :
       std::filesystem::directory_iterator(root / "v" / "index")) {
    EXPECT(f.path().filename() == "index.bin");
    ++files;
  }
  EXPECT(files == 1);
}

void TestMutations() {
  const auto root = FreshRoot();
  IndexStore store(root);
  store.Create("v");
  const std::vector<std::uint64_t> first{0};
  EXPECT(
      Throws<std::invalid_argument>([&] { (void)store.Remove("v", first); }));
  (void)store.Ingest("v", Rows(2000, 6), kDims);

  const std::vector<std::uint64_t> past_end{1999, 2000};
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Remove("v", past_end); }));
  EXPECT(Throws<std::invalid_argument>([&] { (void)store.Remove("v", {}); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Update("v", first, Rows(1, 7), kDims + 1); }));
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Update("v", first, Rows(2, 7), kDims); }));
  std::vector<std::float32_t> outside = Rows(1, 7);
  outside[0] = 2.0F32;
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Update("v", first, outside, kDims); }));
  EXPECT(Throws<IndexNotFound>([&] { (void)store.Remove("w", first); }));
  EXPECT(std::filesystem::file_size(root / "v" / "data" / "mutations.log") ==
         0);

  std::vector<std::uint64_t> doomed(100);
  for (std::size_t i = 0; i < doomed.size(); ++i) {
    doomed[i] = i;
  }
  EXPECT(store.Remove("v", doomed) == 100);
  const auto pruned = store.Rebuild("v");
  EXPECT(pruned.num_vectors == 1900);
  EXPECT(pruned.num_lists ==
         caracal::server::index::DefaultNumLists(1900, kDims));
  EXPECT(pruned.num_lists <
         caracal::server::index::DefaultNumLists(2000, kDims));
  EXPECT(Index(store.IndexFile("v")).shape().num_vectors == 1900);

  const std::vector<std::uint64_t> revived{5, 1500};
  EXPECT(store.Update("v", revived, Rows(2, 8), kDims) == 2);
  EXPECT(store.Rebuild("v").num_vectors == 1901);

  IndexStore again(root);
  EXPECT(again.Rebuild("v").num_vectors == 1901);
}

void TestIngestDuringRebuild() {
  IndexStore store(FreshRoot());
  store.Create("v");
  (void)store.Ingest("v", Rows(4000, 6), kDims);
  std::size_t rebuilt = 0;
  std::thread rebuild([&] { rebuilt = store.Rebuild("v").num_vectors; });
  std::size_t total = 0;
  for (std::uint64_t i = 0; i < 20; ++i) {
    total = store.Ingest("v", Rows(10, 100 + i), kDims);
  }
  rebuild.join();
  EXPECT(total == 4200);
  EXPECT(rebuilt >= 4000 && rebuilt <= 4200 && rebuilt % 10 == 0);
  EXPECT(store.Rebuild("v").num_vectors == 4200);
}

void TestConcurrentRebuilds() {
  IndexStore store(FreshRoot());
  store.Create("v");
  (void)store.Ingest("v", Rows(3000, 7), kDims);
  int ok = 0;
  int conflict = 0;
  std::vector<std::thread> threads;
  std::mutex mu;
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&] {
      try {
        (void)store.Rebuild("v");
        const std::lock_guard lock(mu);
        ++ok;
      } catch (const IndexConflict&) {
        const std::lock_guard lock(mu);
        ++conflict;
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  EXPECT(ok >= 1 && ok + conflict == 2);
}

void TestRecovery() {
  const auto root = FreshRoot();
  {
    IndexStore store(root);
    store.Create("v");
    store.Create("empty");
    (void)store.Ingest("v", Rows(3, 8), kDims);
  }
  {
    std::ofstream data(root / "v" / "data" / "vectors.fvecs",
                       std::ios::binary | std::ios::app);
    data.write("torn!!!", 7);
    std::ofstream(root / "v" / "index" / "index.bin.tmp") << "stale";
  }
  std::filesystem::create_directories(root / "not a name");
  IndexStore store(root);
  EXPECT(!std::filesystem::exists(root / "v" / "index" / "index.bin.tmp"));
  EXPECT(store.Ingest("v", Rows(1, 9), kDims) == 4);
  EXPECT(Throws<std::invalid_argument>(
      [&] { (void)store.Ingest("v", std::vector<std::float32_t>(4), 4); }));
  EXPECT(store.Ingest("empty", std::vector<std::float32_t>(4), 4) == 1);
  EXPECT(Throws<IndexConflict>([&] { store.Create("v"); }));
}

void TestLayouts() {
  const auto root = FreshRoot();
  {
    IndexStore store(root);
    store.Create("colored");
    store.Create("cuckoo", LayoutKind::kCuckoo);
    (void)store.Ingest("colored", Rows(2000, 14), kDims);
    (void)store.Ingest("cuckoo", Rows(2000, 14), kDims);
    const auto colored = store.Rebuild("colored");
    EXPECT(colored.layout == LayoutKind::kColoring && colored.num_buckets > 0);
    const auto cuckoo = store.Rebuild("cuckoo");
    EXPECT(cuckoo.layout == LayoutKind::kCuckoo && cuckoo.num_buckets == 0);
    EXPECT(Index(store.IndexFile("colored")).buckets().has_value());
    EXPECT(!Index(store.IndexFile("cuckoo")).buckets().has_value());
  }
  std::filesystem::remove(root / "colored" / "layout");
  IndexStore store(root);
  EXPECT(store.Rebuild("colored").layout == LayoutKind::kColoring);
  EXPECT(store.Rebuild("cuckoo").layout == LayoutKind::kCuckoo);

  std::ofstream(root / "cuckoo" / "layout") << "bogus\n";
  EXPECT(Throws<std::invalid_argument>([&] { IndexStore again(root); }));
}

void TestDelete() {
  const auto root = FreshRoot();
  IndexStore store(root);
  store.Create("v");
  (void)store.Ingest("v", Rows(2000, 10), kDims);
  (void)store.Rebuild("v");
  const Index open_index(store.IndexFile("v"));
  store.Delete("v");
  EXPECT(!std::filesystem::exists(root / "v"));
  EXPECT(Throws<IndexNotFound>([&] { (void)store.IndexFile("v"); }));
  EXPECT(Throws<IndexNotFound>([&] { (void)store.Rebuild("v"); }));
  EXPECT(open_index.shape().num_vectors == 2000);
  store.Create("v");
  EXPECT(store.Ingest("v", Rows(1, 11), kDims) == 1);
}

void TestWatch() {
  IndexStore store(FreshRoot());
  store.Create("v");
  store.Create("w");
  (void)store.Ingest("v", Rows(2000, 12), kDims);
  (void)store.Ingest("w", Rows(2000, 13), kDims);
  int v_changes = 0;
  int w_changes = 0;
  const auto v_token = store.Watch("v", [&] { ++v_changes; });
  const auto w_token = store.Watch("w", [&] { ++w_changes; });
  (void)store.Rebuild("v");
  EXPECT(v_changes == 1 && w_changes == 0);
  (void)store.Rebuild("v");
  EXPECT(v_changes == 2 && w_changes == 0);
  store.Unwatch(v_token);
  (void)store.Rebuild("v");
  EXPECT(v_changes == 2);
  store.Delete("w");
  EXPECT(w_changes == 1);
  store.Unwatch(w_token);
}

}  // namespace

int main() {
  TestNames();
  TestIngestChecks();
  TestRebuildAndSwap();
  TestMutations();
  TestIngestDuringRebuild();
  TestConcurrentRebuilds();
  TestRecovery();
  TestLayouts();
  TestDelete();
  TestWatch();
  std::puts("index_store_test: all checks passed");
  return 0;
}
