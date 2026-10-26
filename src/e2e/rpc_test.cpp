#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <vector>

#include "brpc/server.h"
#include "src/client/client.hpp"
#include "src/client/rpc/remote_server.hpp"
#include "src/client/rpc/search_client.hpp"
#include "src/common/util/random.hpp"
#include "src/server/rpc/search_server.hpp"
#include "src/server/store/index_store.hpp"
#include "src/testing/check.hpp"

namespace {

using namespace caracal;

constexpr std::size_t kDims = 16;
constexpr std::size_t kVectors = 2000;
constexpr std::size_t kK = 10;

constexpr const char* kIndex = "vectors";

std::vector<std::float32_t> BuildIndex(server::store::IndexStore& store) {
  auto values = common::util::UniformTable(kDims, kVectors);
  store.Create(kIndex);
  (void)store.Ingest(kIndex, values, kDims);
  (void)store.Rebuild(kIndex);
  return values;
}

std::vector<std::float32_t> Row(const std::vector<std::float32_t>& values,
                                std::size_t row) {
  return {values.begin() + row * kDims, values.begin() + (row + 1) * kDims};
}

void TestPrivateSearch(const std::string& address,
                       const std::vector<std::float32_t>& values) {
  const client::rpc::SearchClient searcher(address);
  for (const std::size_t row : {5, 7, 1999}) {
    const std::vector<std::uint32_t> ids =
        searcher.Search(kIndex, Row(values, row), kK);
    EXPECT(ids.size() == kK);
    EXPECT(ids[0] == row);
  }
  EXPECT(testing::Throws<std::invalid_argument>([&] {
    (void)searcher.Search(kIndex, std::vector<std::float32_t>(3), kK);
  }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search(kIndex, Row(values, 5), 0); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search(kIndex, Row(values, 5), kVectors + 1); }));
  const std::vector<std::uint32_t> again =
      searcher.Search(kIndex, Row(values, 42), kK);
  EXPECT(again.size() == kK && again[0] == 42);
}

void TestOneSessionAtATime(const std::string& address,
                           const std::vector<std::float32_t>& values) {
  const client::rpc::RemoteServer holder(address, kIndex);
  const client::rpc::SearchClient searcher(address);
  EXPECT(testing::Throws<std::exception>(
      [&] { (void)searcher.Search(kIndex, Row(values, 5), kK); }));
}

void TestUnknownIndexes(const std::string& address,
                        server::store::IndexStore& store,
                        const std::vector<std::float32_t>& values) {
  const client::rpc::SearchClient searcher(address);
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
  const auto more = common::util::UniformTable(kDims, 100, 7);
  {
    client::rpc::RemoteServer remote(address, kIndex);
    client::Client client(remote.channel(), remote.mpc_link());
    EXPECT(client.Info().num_vectors == kVectors);
    EXPECT(store.Ingest(kIndex, more, kDims) == kVectors + 100);
    EXPECT(store.Rebuild(kIndex).num_vectors == kVectors + 100);
    EXPECT(client.Info().num_vectors == kVectors);
  }
  client::rpc::RemoteServer remote(address, kIndex);
  client::Client client(remote.channel(), remote.mpc_link());
  EXPECT(client.Info().num_vectors == kVectors + 100);
  (void)client.Hello();
  const std::vector<std::float32_t> row(more.begin() + 3 * kDims,
                                        more.begin() + 4 * kDims);
  const std::vector<std::uint32_t> ids = client.PrivateSearch(row, kK);
  EXPECT(ids.size() == kK && ids[0] == kVectors + 3);
}

void TestPlaintextApisAreRefused(const std::string& address,
                                 const std::vector<std::float32_t>& values) {
  client::rpc::RemoteServer remote(address, kIndex);
  client::Client client(remote.channel(), remote.mpc_link());
  EXPECT(client.Info().num_vectors == kVectors);
  const std::vector<std::float32_t> query = Row(values, 5);
  EXPECT(testing::Throws<client::ServerError>(
      [&] { (void)client.Search(query, kK); }));
  const std::vector<std::uint32_t> ids = {5};
  EXPECT(testing::Throws<client::ServerError>(
      [&] { (void)client.GetVectors(ids); }));
  EXPECT(testing::Throws<client::ServerError>([&] { client.EndQuery(); }));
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
                                          std::chrono::seconds(2));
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
  TestPlaintextApisAreRefused(address, values);
  TestUnknownIndexes(address, store, values);
  TestRebuildDuringSession(address, store);
  TestUnreachableServer();
  server.Stop(0);
  server.Join();
  return 0;
}
