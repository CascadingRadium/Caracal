#include <chrono>
#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <thread>

#include "brpc/server.h"
#include "src/client/grpc/private_searcher.hpp"
#include "src/client/rest/http_service.hpp"
#include "src/common/util/flags.hpp"

namespace {

using caracal::common::util::FlagValue;
using caracal::common::util::RequiredFlag;

constexpr auto kRetryInterval = std::chrono::seconds(5);

int Run(std::span<char* const> args) {
  const std::string server = RequiredFlag(args, "server");
  const std::string listen = FlagValue(args, "listen").value_or("0.0.0.0:8080");

  const caracal::client::grpc::PrivateSearcher searcher(server);
  while (true) {
    try {
      const caracal::common::protocol::DatabaseInfo info = searcher.Info();
      std::fprintf(stderr,
                   "caracal: server %s: %zu vectors, %zu dims, %zu lists, "
                   "nprobe %zu\n",
                   server.c_str(), info.num_vectors, info.dims, info.num_lists,
                   info.nprobe);
      break;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "caracal: cannot reach %s (%s), retrying\n",
                   server.c_str(), e.what());
      std::this_thread::sleep_for(kRetryInterval);
    }
  }

  caracal::client::rest::HttpService service(searcher);
  brpc::Server http;
  if (http.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE,
                      "/search => Search") != 0) {
    std::fprintf(stderr, "caracal: cannot register the search endpoint\n");
    return 1;
  }
  brpc::ServerOptions options;
  options.has_builtin_services = false;
  if (http.Start(listen.c_str(), &options) != 0) {
    std::fprintf(stderr, "caracal: cannot listen on %s\n", listen.c_str());
    return 1;
  }
  std::fprintf(stderr, "caracal: POST http://%s/search\n", listen.c_str());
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
