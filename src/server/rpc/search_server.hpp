#pragma once

#include <chrono>
#include <filesystem>
#include <mutex>

#include "grpcpp/grpcpp.h"
#include "src/common/grpc/caracal.grpc.pb.h"
#include "src/server/query_service.hpp"

namespace caracal::server::grpc {

class CaracalService final : public common::grpc::pb::Caracal::Service {
 public:
  CaracalService(std::filesystem::path index,
                 caracal::server::QueryServiceOptions options,
                 std::chrono::milliseconds slot_wait);

  ::grpc::Status Connect(
      ::grpc::ServerContext* context,
      ::grpc::ServerReaderWriter<common::grpc::pb::Frame,
                                 common::grpc::pb::Frame>* stream) override;

 private:
  void Serve(::grpc::ServerContext& context,
             ::grpc::ServerReaderWriter<common::grpc::pb::Frame,
                                        common::grpc::pb::Frame>& stream);
  std::filesystem::path index_;
  caracal::server::QueryServiceOptions options_;
  std::chrono::milliseconds slot_wait_;
  std::timed_mutex slot_;
};

}  // namespace caracal::server::grpc
