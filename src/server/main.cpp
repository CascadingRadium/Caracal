#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <span>
#include <string>

#include "brpc/server.h"
#include "src/common/util/flags.hpp"
#include "src/server/query/service.hpp"
#include "src/server/rpc/search_server.hpp"

namespace {

using caracal::common::util::FlagValue;
using caracal::common::util::RequiredFlag;

constexpr auto kSlotWait = std::chrono::seconds(30);

int Run(std::span<char* const> args) {
  const std::string index = RequiredFlag(args, "index");
  const std::string listen =
      FlagValue(args, "listen").value_or("0.0.0.0:50051");
  caracal::server::query::QueryServiceOptions options;
  if (const auto nprobe = FlagValue(args, "nprobe")) {
    options.nprobe = std::stoul(*nprobe);
  }

  {
    const auto service =
        caracal::server::query::QueryService::Open(index, options);
    std::fprintf(stderr,
                 "caracal: index %s: %zu vectors, %zu dims, %zu lists, "
                 "nprobe %zu\n",
                 index.c_str(), service.num_vectors(), service.dims(),
                 service.num_lists(), service.nprobe());
  }

  caracal::server::rpc::SearchServer search_server(index, options, kSlotWait);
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
  server.RunUntilAskedToQuit();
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
