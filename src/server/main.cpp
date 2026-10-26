#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <span>
#include <string>

#include "grpcpp/grpcpp.h"
#include "src/common/util/flags.hpp"
#include "src/server/grpc/caracal_service.hpp"
#include "src/server/query_service.hpp"

namespace {

using caracal::common::util::FlagValue;
using caracal::common::util::RequiredFlag;

constexpr int kMinPingIntervalMs = 30 * 1000;
constexpr auto kSlotWait = std::chrono::seconds(30);

int Run(std::span<char* const> args) {
  const std::string index = RequiredFlag(args, "index");
  const std::string listen =
      FlagValue(args, "listen").value_or("0.0.0.0:50051");
  caracal::server::QueryServiceOptions options;
  if (const auto nprobe = FlagValue(args, "nprobe")) {
    options.nprobe = std::stoul(*nprobe);
  }

  {
    const auto service = caracal::server::QueryService::Open(index, options);
    std::fprintf(stderr,
                 "caracal: index %s: %zu vectors, %zu dims, %zu lists, "
                 "nprobe %zu\n",
                 index.c_str(), service.num_vectors(), service.dims(),
                 service.num_lists(), service.nprobe());
  }

  caracal::server::grpc::CaracalService service(index, options, kSlotWait);
  ::grpc::ServerBuilder builder;
  builder.AddListeningPort(listen, ::grpc::InsecureServerCredentials());
  builder.SetMaxReceiveMessageSize(-1);
  builder.SetMaxSendMessageSize(-1);
  builder.AddChannelArgument(
      GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS,
      kMinPingIntervalMs);
  builder.RegisterService(&service);
  const std::unique_ptr<::grpc::Server> server = builder.BuildAndStart();
  if (server == nullptr) {
    std::fprintf(stderr, "caracal: cannot listen on %s\n", listen.c_str());
    return 1;
  }
  std::fprintf(stderr, "caracal: serving gRPC on %s\n", listen.c_str());
  server->Wait();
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
