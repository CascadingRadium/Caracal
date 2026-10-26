#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "grpcpp/grpcpp.h"
#include "src/common/grpc/caracal.grpc.pb.h"
#include "src/common/grpc/mpc_channel.hpp"
#include "src/common/protocol/channel.hpp"
#include "yacl/link/context.h"

namespace caracal::client::grpc {

class RemoteServer {
 public:
  explicit RemoteServer(const std::string& address);
  ~RemoteServer();
  RemoteServer(const RemoteServer&) = delete;
  RemoteServer& operator=(const RemoteServer&) = delete;

  [[nodiscard]] common::protocol::Channel& channel() noexcept {
    return channel_;
  }
  [[nodiscard]] std::shared_ptr<yacl::link::Context> mpc_link() const {
    return mpc_link_;
  }

 private:
  bool Write(const common::grpc::pb::Frame& frame);
  void ReadFrames();
  void WriteRequests();
  void Stop();
  std::shared_ptr<::grpc::Channel> grpc_channel_;
  std::unique_ptr<common::grpc::pb::Caracal::Stub> stub_;
  ::grpc::ClientContext context_;
  std::unique_ptr<::grpc::ClientReaderWriter<common::grpc::pb::Frame,
                                             common::grpc::pb::Frame>>
      stream_;
  std::mutex write_mu_;
  common::protocol::Channel channel_;
  std::shared_ptr<common::grpc::MpcChannel> mpc_;
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::thread reader_;
  std::thread writer_;
};

}  // namespace caracal::client::grpc
