#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <span>
#include <string>

#include "brpc/server.h"
#include "src/common/util/flags.hpp"
#include "src/server/query/service.hpp"
#include "src/server/rest/index_admin.hpp"
#include "src/server/rpc/search_server.hpp"
#include "src/server/store/index_store.hpp"

namespace {

using caracal::common::util::FlagValue;

constexpr auto kSlotWait = std::chrono::seconds(30);

int Run(std::span<char* const> args) {
  const std::filesystem::path data_dir =
      FlagValue(args, "data_dir").value_or("/opt/caracal");
  std::filesystem::create_directories(data_dir);
  const std::string listen =
      FlagValue(args, "listen").value_or("0.0.0.0:50051");
  const std::string rest_listen =
      FlagValue(args, "rest_listen").value_or("0.0.0.0:8081");
  caracal::server::query::QueryServiceOptions options;
  if (const auto nprobe = FlagValue(args, "nprobe")) {
    options.nprobe = std::stoul(*nprobe);
  }

  caracal::server::store::IndexStore store(data_dir, options.nprobe);
  std::fprintf(stderr, "caracal: data directory %s\n", data_dir.c_str());

  caracal::server::rpc::SearchServer search_server(store, options, kSlotWait);
  brpc::Server server;
  if (server.AddService(&search_server, brpc::SERVER_DOESNT_OWN_SERVICE) != 0) {
    std::fprintf(stderr, "caracal: cannot register the search service\n");
    return 1;
  }
  brpc::ServerOptions server_options;
  server_options.has_builtin_services = false;
  if (server.Start(listen.c_str(), &server_options) != 0) {
    std::fprintf(stderr, "caracal: cannot listen on %s\n", listen.c_str());
    return 1;
  }
  std::fprintf(stderr, "caracal: serving brpc on %s\n", listen.c_str());

  caracal::server::rest::IndexAdmin admin(store);
  brpc::Server http;
  if (http.AddService(&admin, brpc::SERVER_DOESNT_OWN_SERVICE,
                      "/api/index/create => Create,"
                      "/api/index/ingest => Ingest,"
                      "/api/index/rebuild => Rebuild,"
                      "/api/index/delete => Delete") != 0) {
    std::fprintf(stderr, "caracal: cannot register the admin endpoints\n");
    return 1;
  }
  brpc::ServerOptions http_options;
  http_options.has_builtin_services = false;
  if (http.Start(rest_listen.c_str(), &http_options) != 0) {
    std::fprintf(stderr, "caracal: cannot listen on %s\n", rest_listen.c_str());
    return 1;
  }
  std::fprintf(
      stderr,
      "caracal: POST http://%s/api/index/{create,ingest,rebuild,delete}\n",
      rest_listen.c_str());
  server.RunUntilAskedToQuit();
  http.Stop(0);
  http.Join();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(std::span<char* const>(argv, static_cast<std::size_t>(argc)));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "caracal: %s\n", e.what());
    return 1;
  }
}
