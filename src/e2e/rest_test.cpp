#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <set>
#include <stdfloat>
#include <string>
#include <vector>

#include "brpc/channel.h"
#include "brpc/controller.h"
#include "brpc/server.h"
#include "json2pb/json_to_pb.h"
#include "json2pb/pb_to_json.h"
#include "src/client/rest/caracal_client.hpp"
#include "src/client/rest/http.pb.h"
#include "src/client/rpc/search_client.hpp"
#include "src/server/index/index.hpp"
#include "src/server/rest/admin.pb.h"
#include "src/server/rest/index_admin.hpp"
#include "src/server/rpc/search_server.hpp"
#include "src/server/store/index_store.hpp"
#include "src/testing/check.hpp"
#include "src/testing/data.hpp"

namespace {

using namespace caracal;

constexpr std::size_t kDims = 16;
constexpr std::size_t kVectors = 2000;
constexpr std::size_t kOneListVectors = 180;
constexpr int kOk = 200;

struct Reply {
  int status;
  std::string body;
};

Reply Call(const std::string& address, const std::string& path,
           const std::string& body,
           brpc::HttpMethod method = brpc::HTTP_METHOD_POST) {
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.protocol = brpc::PROTOCOL_HTTP;
  options.timeout_ms = 300 * 1000;
  options.max_retry = 0;
  EXPECT(channel.Init(address.c_str(), &options) == 0);
  brpc::Controller cntl;
  cntl.http_request().uri() = path;
  cntl.http_request().set_method(method);
  cntl.http_request().set_content_type("application/json");
  cntl.request_attachment().append(body);
  channel.CallMethod(nullptr, &cntl, nullptr, nullptr, nullptr);
  return {cntl.http_response().status_code(),
          cntl.response_attachment().to_string()};
}

std::string Json(const google::protobuf::Message& message) {
  std::string json;
  EXPECT(json2pb::ProtoMessageToJson(message, &json));
  return json;
}

template <typename T>
T Parse(const Reply& reply) {
  T message;
  EXPECT(json2pb::JsonToProtoMessage(reply.body, &message));
  return message;
}

std::string IndexJson(const std::string& index) {
  server::rest::pb::IndexRequest request;
  request.set_index(index);
  return Json(request);
}

std::string CreateJson(const std::string& index, const std::string& layout) {
  server::rest::pb::CreateRequest request;
  request.set_index(index);
  request.set_layout(layout);
  return Json(request);
}

std::string IngestJson(const std::string& index,
                       const std::vector<std::float32_t>& values,
                       std::size_t first, std::size_t rows, std::size_t dims) {
  server::rest::pb::IngestRequest request;
  request.set_index(index);
  request.set_dims(static_cast<std::uint32_t>(dims));
  for (std::size_t i = first * dims; i < (first + rows) * dims; ++i) {
    request.add_vectors(static_cast<float>(values[i]));
  }
  return Json(request);
}

std::string MutationJson(const std::string& index, const std::string& op,
                         const std::vector<std::uint64_t>& ids,
                         const std::vector<std::float32_t>& values,
                         std::size_t first) {
  server::rest::pb::IngestRequest request;
  request.set_index(index);
  request.set_operator_(op);
  for (const std::uint64_t id : ids) {
    request.add_ids(id);
  }
  if (op == "update") {
    request.set_dims(static_cast<std::uint32_t>(kDims));
    for (std::size_t i = first * kDims; i < (first + ids.size()) * kDims; ++i) {
      request.add_vectors(static_cast<float>(values[i]));
    }
  }
  return Json(request);
}

std::string SearchJson(const std::string& index,
                       const std::vector<std::float32_t>& values,
                       std::size_t row, std::uint32_t k) {
  client::rest::pb::SearchRequest request;
  request.set_index(index);
  request.set_k(k);
  for (std::size_t i = row * kDims; i < (row + 1) * kDims; ++i) {
    request.add_vector(static_cast<float>(values[i]));
  }
  return Json(request);
}

void TestAdminAndSearch(const std::string& admin, const std::string& search) {
  const auto values = testing::UniformTable(kDims, kVectors);

  const Reply created = Call(admin, "/api/index/create", IndexJson("v"));
  EXPECT(created.status == kOk && created.body.empty());
  EXPECT(Call(admin, "/api/index/create", IndexJson("v")).status == 409);
  EXPECT(Call(admin, "/api/index/create", IndexJson("../x")).status == 400);
  EXPECT(Call(admin, "/api/index/create", IndexJson("w"), brpc::HTTP_METHOD_GET)
             .status == 405);
  EXPECT(Call(admin, "/api/index/create", "{not json").status == 400);

  EXPECT(Call(search, "/api/index/search", SearchJson("v", values, 5, 10))
             .status == 404);

  const Reply first =
      Call(admin, "/api/index/ingest", IngestJson("v", values, 0, 1000, kDims));
  EXPECT(first.status == kOk && first.body.empty());
  const Reply second = Call(admin, "/api/index/ingest",
                            IngestJson("v", values, 1000, 1000, kDims));
  EXPECT(second.status == kOk && second.body.empty());
  EXPECT(Call(admin, "/api/index/ingest", IngestJson("v", values, 0, 2, 8))
             .status == 400);
  EXPECT(
      Call(admin, "/api/index/ingest", IngestJson("nope", values, 0, 1, kDims))
          .status == 404);

  const Reply rebuilt = Call(admin, "/api/index/rebuild", IndexJson("v"));
  EXPECT(rebuilt.status == kOk && rebuilt.body.empty());
  EXPECT(Call(admin, "/api/index/rebuild", IndexJson("nope")).status == 404);

  const Reply found =
      Call(search, "/api/index/search", SearchJson("v", values, 5, 10));
  EXPECT(found.status == kOk);
  const auto ids = Parse<client::rest::pb::SearchResponse>(found);
  EXPECT(ids.ids_size() == 10 && ids.ids(0) == 5);
  EXPECT(Call(search, "/api/index/search", SearchJson("nope", values, 5, 10))
             .status == 404);
  EXPECT(Call(search, "/api/index/search", SearchJson("v", values, 5, 10),
              brpc::HTTP_METHOD_GET)
             .status == 405);

  const Reply deleted = Call(admin, "/api/index/delete", IndexJson("v"));
  EXPECT(deleted.status == kOk && deleted.body.empty());
  EXPECT(Call(admin, "/api/index/delete", IndexJson("v")).status == 404);
  int status = kOk;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (status == kOk && std::chrono::steady_clock::now() < deadline) {
    status = Call(search, "/api/index/search", SearchJson("v", values, 5, 10))
                 .status;
  }
  EXPECT(status == 404);
}

void TestLayouts(const std::string& admin, const std::string& search) {
  const auto values = testing::UniformTable(kDims, kVectors);
  EXPECT(Call(admin, "/api/index/create", CreateJson("odd", "bogus")).status ==
         400);
  EXPECT(Call(admin, "/api/index/create", CreateJson("c", "cuckoo")).status ==
         kOk);
  EXPECT(Call(admin, "/api/index/create", CreateJson("k", "coloring")).status ==
         kOk);
  for (const std::string index : {"c", "k"}) {
    EXPECT(Call(admin, "/api/index/ingest",
                IngestJson(index, values, 0, kVectors, kDims))
               .status == kOk);
    EXPECT(Call(admin, "/api/index/rebuild", IndexJson(index)).status == kOk);
    const Reply found =
        Call(search, "/api/index/search", SearchJson(index, values, 5, 10));
    EXPECT(found.status == kOk);
    const auto ids = Parse<client::rest::pb::SearchResponse>(found);
    EXPECT(ids.ids_size() == 10 && ids.ids(0) == 5);
  }
  EXPECT(Call(admin, "/api/index/create", CreateJson("odd", "")).status == kOk);
  for (const std::string index : {"c", "k", "odd"}) {
    EXPECT(Call(admin, "/api/index/delete", IndexJson(index)).status == kOk);
  }
}

std::vector<std::uint64_t> Search(const std::string& search,
                                  const std::vector<std::float32_t>& values,
                                  std::size_t row) {
  const Reply found =
      Call(search, "/api/index/search", SearchJson("m", values, row, 10));
  EXPECT(found.status == kOk);
  const auto ids = Parse<client::rest::pb::SearchResponse>(found);
  return {ids.ids().begin(), ids.ids().end()};
}

std::size_t LiveVectors(const server::store::IndexStore& store) {
  return server::index::Index(store.IndexFile("m")).shape().num_vectors;
}

void TestMutations(const std::string& admin, const std::string& search,
                   const server::store::IndexStore& store) {
  const auto base = testing::UniformTable(kDims, kOneListVectors);
  const auto fresh = testing::UniformTable(kDims, 8, 99);
  const auto post = [&](const std::string& body) {
    return Call(admin, "/api/index/ingest", body).status;
  };
  EXPECT(Call(admin, "/api/index/create", IndexJson("m")).status == kOk);
  EXPECT(post(MutationJson("m", "delete", {0}, {}, 0)) == 400);
  EXPECT(post(IngestJson("m", base, 0, kOneListVectors, kDims)) == kOk);

  server::rest::pb::IngestRequest with_ids;
  with_ids.set_index("m");
  with_ids.set_dims(kDims);
  with_ids.add_ids(3);
  for (std::size_t i = 0; i < kDims; ++i) {
    with_ids.add_vectors(0.5F);
  }
  EXPECT(post(Json(with_ids)) == 400);
  with_ids.set_operator_("upsert");
  EXPECT(post(Json(with_ids)) == 400);
  with_ids.set_operator_("delete");
  EXPECT(post(Json(with_ids)) == 400);
  with_ids.clear_index();
  with_ids.set_operator_("update");
  EXPECT(post(Json(with_ids)) == 400);
  EXPECT(post(MutationJson("m", "update", {3, 4}, fresh, 0)) == kOk);
  EXPECT(post(MutationJson("m", "delete", {}, {}, 0)) == 400);
  EXPECT(post(MutationJson("m", "delete", {5, kOneListVectors}, {}, 0)) == 400);
  EXPECT(post(MutationJson("nope", "delete", {5}, {}, 0)) == 404);

  std::vector<std::uint64_t> doomed;
  for (std::uint64_t id = 0; id < 40; ++id) {
    doomed.push_back(id);
  }
  EXPECT(post(MutationJson("m", "delete", doomed, {}, 0)) == kOk);
  EXPECT(post(MutationJson("m", "update", {100, 101, 102}, fresh, 0)) == kOk);
  EXPECT(post(MutationJson("m", "delete", {150}, {}, 0)) == kOk);
  EXPECT(post(MutationJson("m", "update", {150}, fresh, 3)) == kOk);
  EXPECT(post(MutationJson("m", "update", {1}, fresh, 4)) == kOk);
  EXPECT(Call(admin, "/api/index/rebuild", IndexJson("m")).status == kOk);
  EXPECT(LiveVectors(store) == kOneListVectors - 40 + 1);

  std::set<std::uint64_t> gone(doomed.begin(), doomed.end());
  gone.erase(1);
  for (std::size_t row = 2; row < 12; ++row) {
    for (const std::uint64_t id : Search(search, base, row)) {
      EXPECT(!gone.contains(id));
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT(Search(search, fresh, i).front() == 100 + i);
    EXPECT(Search(search, base, 100 + i).front() != 100 + i);
  }
  EXPECT(Search(search, fresh, 3).front() == 150);
  EXPECT(Search(search, fresh, 4).front() == 1);
  EXPECT(Search(search, base, 50).front() == 50);

  EXPECT(post(MutationJson("m", "delete", {100}, {}, 0)) == kOk);
  EXPECT(Call(admin, "/api/index/rebuild", IndexJson("m")).status == kOk);
  EXPECT(LiveVectors(store) == kOneListVectors - 40);
  for (const std::uint64_t id : Search(search, fresh, 0)) {
    EXPECT(id != 100);
  }
  EXPECT(Call(admin, "/api/index/delete", IndexJson("m")).status == kOk);
}

std::string Start(brpc::Server& server) {
  brpc::ServerOptions options;
  options.has_builtin_services = false;
  EXPECT(server.Start("127.0.0.1:0", &options) == 0);
  return "127.0.0.1:" + std::to_string(server.listen_address().port);
}

}  // namespace

int main() {
  const auto root = testing::TempDir() / "rest_test_store";
  std::filesystem::remove_all(root);
  server::store::IndexStore store(root);

  server::rpc::SearchServer search_server(store, {.nprobe = 4},
                                          std::chrono::seconds(2));
  brpc::Server rpc;
  EXPECT(rpc.AddService(&search_server, brpc::SERVER_DOESNT_OWN_SERVICE) == 0);
  const std::string rpc_address = Start(rpc);

  server::rest::IndexAdmin index_admin(store);
  brpc::Server admin;
  EXPECT(admin.AddService(&index_admin, brpc::SERVER_DOESNT_OWN_SERVICE,
                          "/api/index/create => Create,"
                          "/api/index/ingest => Ingest,"
                          "/api/index/rebuild => Rebuild,"
                          "/api/index/delete => Delete") == 0);
  const std::string admin_address = Start(admin);

  client::rpc::SearchClient search_client(rpc_address,
                                          std::chrono::seconds(120));
  client::rest::CaracalClient caracal_client(search_client);
  brpc::Server search;
  EXPECT(search.AddService(&caracal_client, brpc::SERVER_DOESNT_OWN_SERVICE,
                           "/api/index/search => Search") == 0);
  const std::string search_address = Start(search);

  TestAdminAndSearch(admin_address, search_address);
  TestLayouts(admin_address, search_address);
  TestMutations(admin_address, search_address, store);

  for (brpc::Server* server : {&search, &admin, &rpc}) {
    server->Stop(0);
    server->Join();
  }
  std::puts("rest_test: all checks passed");
  return 0;
}
