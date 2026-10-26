#include <chrono>
#include <cstdio>
#include <exception>
#include <span>
#include <string>

#include "brpc/server.h"
#include "src/client/rest/caracal_client.hpp"
#include "src/client/rpc/search_client.hpp"
#include "src/common/util/flags.hpp"

namespace {

using caracal::common::util::FlagValue;
using caracal::common::util::RequiredFlag;

int Run(std::span<char* const> args) {
  const std::string server = RequiredFlag(args, "server");
  const std::string listen = FlagValue(args, "listen").value_or("0.0.0.0:8080");

  const auto queue_timeout = std::chrono::seconds(
      std::stoul(FlagValue(args, "queue_timeout").value_or("120")));
  caracal::client::rpc::SearchClient search_client(server, queue_timeout);

  caracal::client::rest::CaracalClient caracal_client(search_client);
  brpc::Server http;
  if (http.AddService(&caracal_client, brpc::SERVER_DOESNT_OWN_SERVICE,
                      "/api/index/search => Search") != 0) {
    std::fprintf(stderr, "caracal: cannot register the search endpoint\n");
    return 1;
  }
  brpc::ServerOptions options;
  options.has_builtin_services = false;
  if (http.Start(listen.c_str(), &options) != 0) {
    std::fprintf(stderr, "caracal: cannot listen on %s\n", listen.c_str());
    return 1;
  }
  std::fprintf(stderr, "caracal: POST http://%s/api/index/search (server %s)\n",
               listen.c_str(), server.c_str());
  http.RunUntilAskedToQuit();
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
