#pragma once

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "brpc/channel.h"
#include "src/common/protocol/channel.hpp"
#include "src/common/rpc/frame_stream.hpp"
#include "src/common/rpc/mpc_channel.hpp"
#include "yacl/link/context.h"

namespace caracal::client::rpc {

class IndexNotFound : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class RemoteServer {
 public:
  RemoteServer(const std::string& address, const std::string& index,
               const std::string& replaces = {},
               std::function<void()> on_index_changed = {});
  ~RemoteServer();
  RemoteServer(const RemoteServer&) = delete;
  RemoteServer& operator=(const RemoteServer&) = delete;

  [[nodiscard]] common::protocol::Channel& channel() noexcept {
    return channel_;
  }
  [[nodiscard]] std::shared_ptr<yacl::link::Context> mpc_link() const {
    return mpc_link_;
  }
  [[nodiscard]] const std::string& session_token() const noexcept {
    return session_token_;
  }

 private:
  void OnFrame(common::rpc::pb::Frame& frame);
  void WriteRequests();
  void Stop();
  common::protocol::Channel channel_;
  std::function<void()> on_index_changed_;
  std::string session_token_;
  std::shared_ptr<common::rpc::MpcChannel> mpc_;
  common::rpc::FrameStream stream_;
  brpc::Channel rpc_channel_;
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::thread writer_;
};

}  // namespace caracal::client::rpc
