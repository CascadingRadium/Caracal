#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <thread>
#include <vector>

#include "brpc/server.h"
#include "src/client/client.hpp"
#include "src/client/rpc/remote_server.hpp"
#include "src/client/rpc/search_client.hpp"
#include "src/server/rpc/search_server.hpp"
#include "src/server/store/index_store.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using namespace caracal;

constexpr std::size_t kDims = 16;
constexpr std::size_t kVectors = 2000;
constexpr std::size_t kK = 10;
constexpr auto kQueueTimeout = std::chrono::seconds(120);

constexpr const char* kIndex = "vectors";

std::vector<std::float32_t> BuildIndex(server::store::IndexStore& store) {
  auto values = testing::UniformTable(kDims, kVectors);
  store.Create(kIndex);
  (void)store.Ingest(kIndex, values, kDims);
  (void)store.Rebuild(kIndex);
  return values;
}

std::vector<std::float32_t> Row(const std::vector<std::float32_t>& values,
                                std::size_t row) {
  return {values.begin() + row * kDims, values.begin() + (row + 1) * kDims};
}

// Batch PIR always fetches the list nearest the query but may drop a farther
// one, a fresh draw each search, so a stored row can take a few searches to
// come back first. Returns the first ID of the last search.
constexpr int kTries = 20;

std::uint32_t FirstHit(client::rpc::SearchClient& searcher,
                       const std::string& index,
                       const std::vector<std::float32_t>& query,
                       std::uint32_t want) {
  std::uint32_t first = 0;
  for (int i = 0; i < kTries; ++i) {
    first = searcher.Search(index, query, kK)[0];
    if (first == want) {
      break;
    }
  }
  return first;
}

void TestPrivateSearch(const std::string& address,
                       const std::vector<std::float32_t>& values) {
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  for (const std::uint32_t row : {5U, 7U, 1999U}) {
    EXPECT(searcher.Search(kIndex, Row(values, row), kK).size() == kK);
    EXPECT(FirstHit(searcher, kIndex, Row(values, row), row) == row);
  }
  EXPECT(testing::Throws<std::invalid_argument>([&] {
    (void)searcher.Search(kIndex, std::vector<std::float32_t>(3), kK);
  }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search(kIndex, Row(values, 5), 0); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search(kIndex, Row(values, 5), kVectors + 1); }));
  EXPECT(FirstHit(searcher, kIndex, Row(values, 42), 42) == 42);
}

void TestOneSessionAtATime(const std::string& address,
                           const std::vector<std::float32_t>& values) {
  const client::rpc::RemoteServer holder(address, kIndex);
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(testing::Throws<std::exception>(
      [&] { (void)searcher.Search(kIndex, Row(values, 5), kK); }));
}

void TestUnknownIndexes(const std::string& address,
                        server::store::IndexStore& store,
                        const std::vector<std::float32_t>& values) {
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(testing::Throws<client::rpc::IndexNotFound>(
      [&] { (void)searcher.Search("missing", Row(values, 5), kK); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search("../etc", Row(values, 5), kK); }));
  store.Create("unbuilt");
  (void)store.Ingest("unbuilt", Row(values, 5), kDims);
  EXPECT(testing::Throws<client::rpc::IndexNotFound>(
      [&] { (void)searcher.Search("unbuilt", Row(values, 5), kK); }));
}

void TestRebuildDuringSession(const std::string& address,
                              server::store::IndexStore& store) {
  const auto more = testing::UniformTable(kDims, 100, 7);
  client::rpc::RemoteServer remote(address, kIndex);
  client::Client client(remote.channel(), remote.mpc_link());
  EXPECT(client.Info().num_vectors == kVectors);
  client.Hello();
  EXPECT(store.Ingest(kIndex, more, kDims) == kVectors + 100);
  EXPECT(store.Rebuild(kIndex).num_vectors == kVectors + 100);
  EXPECT(client.Info().num_vectors == kVectors + 100);
  client.Hello();
  const std::vector<std::float32_t> row(more.begin() + 3 * kDims,
                                        more.begin() + 4 * kDims);
  std::vector<std::uint32_t> ids;
  for (int i = 0; i < kTries && (ids.empty() || ids[0] != kVectors + 3); ++i) {
    ids = client.PrivateSearch(row, kK);
  }
  EXPECT(ids.size() == kK && ids[0] == kVectors + 3);
}

void TestConcurrentSearches(const std::string& address,
                            const std::vector<std::float32_t>& values) {
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(FirstHit(searcher, kIndex, Row(values, 9), 9) == 9);
  const std::vector<std::uint32_t> rows = {11, 222, 333, 1444};
  std::vector<std::uint32_t> first(rows.size());
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    threads.emplace_back([&, i] {
      first[i] = FirstHit(searcher, kIndex, Row(values, rows[i]), rows[i]);
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    EXPECT(first[i] == rows[i]);
  }
}

void TestQueueTimeout(const std::string& address,
                      const std::vector<std::float32_t>& values) {
  client::rpc::SearchClient searcher(address, std::chrono::milliseconds(50));
  EXPECT(FirstHit(searcher, kIndex, Row(values, 9), 9) == 9);
  std::atomic<int> ok = 0;
  std::atomic<int> timeouts = 0;
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < 6; ++i) {
    threads.emplace_back([&, i] {
      try {
        ok += searcher.Search(kIndex, Row(values, 20 + i), kK).size() == kK;
      } catch (const client::rpc::QueueTimeout&) {
        ++timeouts;
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  EXPECT(ok >= 1 && timeouts >= 1 && ok + timeouts == 6);
}

void TestWarmSessionHoldsSlot(const std::string& address,
                              const std::vector<std::float32_t>& values) {
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(FirstHit(searcher, kIndex, Row(values, 9), 9) == 9);
  EXPECT(testing::Throws<std::runtime_error>(
      [&] { client::rpc::RemoteServer other(address, kIndex); }));
  EXPECT(FirstHit(searcher, kIndex, Row(values, 10), 10) == 10);
}

void TestSearchAcrossRebuild(const std::string& address,
                             server::store::IndexStore& store,
                             const std::vector<std::float32_t>& values) {
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(FirstHit(searcher, kIndex, Row(values, 5), 5) == 5);
  std::atomic<bool> stop = false;
  std::atomic<int> served = 0;
  std::atomic<int> failed = 0;
  std::thread load([&] {
    while (!stop) {
      try {
        served += searcher.Search(kIndex, Row(values, 5), kK)[0] == 5;
      } catch (const std::exception&) {
        ++failed;
      }
    }
  });
  const auto more = testing::UniformTable(kDims, 50, 9);
  const std::size_t total = store.Ingest(kIndex, more, kDims);
  (void)store.Rebuild(kIndex);
  const std::vector<std::float32_t> fresh(more.begin() + 7 * kDims,
                                          more.begin() + 8 * kDims);
  const std::uint32_t fresh_id = total - 50 + 7;
  bool found = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(90);
  while (!found && std::chrono::steady_clock::now() < deadline) {
    found = searcher.Search(kIndex, fresh, kK)[0] == fresh_id;
  }
  stop = true;
  load.join();
  EXPECT(found);
  EXPECT(failed == 0 && served > 0);
}

void TestIndexSwitch(const std::string& address,
                     server::store::IndexStore& store,
                     const std::vector<std::float32_t>& values) {
  const auto other = testing::UniformTable(kDims, 500, 21);
  store.Create("other");
  (void)store.Ingest("other", other, kDims);
  (void)store.Rebuild("other");
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(FirstHit(searcher, kIndex, Row(values, 5), 5) == 5);
  EXPECT(FirstHit(searcher, "other", Row(other, 3), 3) == 3);
  EXPECT(FirstHit(searcher, kIndex, Row(values, 7), 7) == 7);
}

void TestDeletedIndex(const std::string& address,
                      server::store::IndexStore& store) {
  const auto doomed = testing::UniformTable(kDims, 500, 31);
  store.Create("doomed");
  (void)store.Ingest("doomed", doomed, kDims);
  (void)store.Rebuild("doomed");
  client::rpc::SearchClient searcher(address, kQueueTimeout);
  EXPECT(FirstHit(searcher, "doomed", Row(doomed, 4), 4) == 4);
  store.Delete("doomed");
  bool gone = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (!gone && std::chrono::steady_clock::now() < deadline) {
    try {
      (void)searcher.Search("doomed", Row(doomed, 4), kK);
    } catch (const client::rpc::IndexNotFound&) {
      gone = true;
    }
  }
  EXPECT(gone);
}

void TestUnreachableServer() {
  EXPECT(testing::Throws<std::runtime_error>(
      [] { client::rpc::RemoteServer remote("127.0.0.1:1", kIndex); }));
}

}  // namespace

int main() {
  const auto root = testing::TempDir() / "rpc_test_store";
  std::filesystem::remove_all(root);
  server::store::IndexStore store(root);
  const std::vector<std::float32_t> values = BuildIndex(store);
  server::rpc::SearchServer search_server(store, {.nprobe = 4},
                                          std::chrono::seconds(5));
  brpc::Server server;
  EXPECT(server.AddService(&search_server, brpc::SERVER_DOESNT_OWN_SERVICE) ==
         0);
  brpc::ServerOptions options;
  options.has_builtin_services = false;
  EXPECT(server.Start("127.0.0.1:0", &options) == 0);
  const std::string address =
      "127.0.0.1:" + std::to_string(server.listen_address().port);

  TestPrivateSearch(address, values);
  TestOneSessionAtATime(address, values);
  TestUnknownIndexes(address, store, values);
  TestRebuildDuringSession(address, store);
  TestConcurrentSearches(address, values);
  TestQueueTimeout(address, values);
  TestWarmSessionHoldsSlot(address, values);
  TestSearchAcrossRebuild(address, store, values);
  TestIndexSwitch(address, store, values);
  TestDeletedIndex(address, store);
  TestUnreachableServer();
  server.Stop(0);
  server.Join();
  return 0;
}
