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

#include "grpcpp/grpcpp.h"
#include "src/client/client.hpp"
#include "src/client/grpc/private_searcher.hpp"
#include "src/client/grpc/remote_server.hpp"
#include "src/common/util/random.hpp"
#include "src/server/grpc/caracal_service.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/testing/check.hpp"

namespace {

using namespace caracal;

constexpr std::size_t kDims = 16;
constexpr std::size_t kVectors = 2000;
constexpr std::size_t kK = 10;

std::filesystem::path IndexPath() {
  return caracal::testing::TempDir() / "grpc_test.bin";
}

std::vector<std::float32_t> WriteIndex() {
  auto values = common::util::UniformTable(kDims, kVectors);
  const server::index::Corpus table =
      server::index::Corpus::CreateTemp(kDims, values);
  server::index::WriteIndex(
      IndexPath(), server::index::KMeans({.num_clusters = 20}).fit(table),
      table);
  return values;
}

std::vector<std::float32_t> Row(const std::vector<std::float32_t>& values,
                                std::size_t row) {
  return {values.begin() + row * kDims, values.begin() + (row + 1) * kDims};
}

void TestPrivateSearch(const std::string& address,
                       const std::vector<std::float32_t>& values) {
  const client::grpc::PrivateSearcher searcher(address);
  const common::protocol::DatabaseInfo info = searcher.Info();
  EXPECT(info.dims == kDims && info.num_vectors == kVectors);
  EXPECT(info.num_lists == 20 && info.nprobe == 4);
  for (const std::size_t row : {5, 7, 1999}) {
    const std::vector<std::uint32_t> ids =
        searcher.Search(Row(values, row), kK);
    EXPECT(ids.size() == kK);
    EXPECT(ids[0] == row);
  }
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search(std::vector<std::float32_t>(3), kK); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)searcher.Search(Row(values, 5), 0); }));
  EXPECT(testing::Throws<client::ServerError>(
      [&] { (void)searcher.Search(Row(values, 5), kVectors); }));
  const std::vector<std::uint32_t> again = searcher.Search(Row(values, 42), kK);
  EXPECT(again.size() == kK && again[0] == 42);
}

void TestOneSessionAtATime(const std::string& address,
                           const std::vector<std::float32_t>& values) {
  const client::grpc::RemoteServer holder(address);
  const client::grpc::PrivateSearcher searcher(address);
  EXPECT(testing::Throws<std::exception>(
      [&] { (void)searcher.Search(Row(values, 5), kK); }));
}

void TestPlaintextApisAreRefused(const std::string& address,
                                 const std::vector<std::float32_t>& values) {
  client::grpc::RemoteServer remote(address);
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
      [] { client::grpc::RemoteServer remote("127.0.0.1:1"); }));
}

}  // namespace

int main() {
  const std::vector<std::float32_t> values = WriteIndex();
  server::grpc::CaracalService service(IndexPath(), {.nprobe = 4},
                                       std::chrono::seconds(2));
  ::grpc::ServerBuilder builder;
  int port = 0;
  builder.AddListeningPort("127.0.0.1:0", ::grpc::InsecureServerCredentials(),
                           &port);
  builder.SetMaxReceiveMessageSize(-1);
  builder.SetMaxSendMessageSize(-1);
  builder.RegisterService(&service);
  const std::unique_ptr<::grpc::Server> server = builder.BuildAndStart();
  EXPECT(server != nullptr && port != 0);
  const std::string address = "127.0.0.1:" + std::to_string(port);

  TestPrivateSearch(address, values);
  TestOneSessionAtATime(address, values);
  TestPlaintextApisAreRefused(address, values);
  TestUnreachableServer();
  server->Shutdown();
  return 0;
}
