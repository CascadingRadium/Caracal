#include "src/client/rpc/remote_server.hpp"

#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <utility>

#include "brpc/controller.h"
#include "brpc/errno.pb.h"
#include "src/common/mpc/session.hpp"
#include "src/common/rpc/convert.hpp"

namespace caracal::client::rpc {

namespace {

namespace pb = common::rpc::pb;

using common::protocol::ChannelClosed;
using common::protocol::ErrorResponse;
using common::protocol::Request;
using common::rpc::FromProto;
using common::rpc::MakeMpcLink;
using common::rpc::MpcChannel;
using common::rpc::ToProto;

constexpr int kConnectTimeoutMs = 10 * 1000;
constexpr int kSessionGrantTimeoutMs = 60 * 1000;

}  // namespace

RemoteServer::RemoteServer(const std::string& address, const std::string& index,
                           const std::string& replaces,
                           std::function<void()> on_index_changed)
    : on_index_changed_(std::move(on_index_changed)),
      mpc_(std::make_shared<MpcChannel>(
          [this](const std::string& key, yacl::ByteContainerView value) {
            pb::Frame frame;
            frame.mutable_mpc()->set_key(key);
            frame.mutable_mpc()->set_value(value.data(), value.size());
            return stream_.Write(frame);
          })),
      stream_([this](pb::Frame& frame) { OnFrame(frame); },
              [this] {
                channel_.Close();
                mpc_->Abort();
              }) {
  brpc::ChannelOptions options;
  options.protocol = brpc::PROTOCOL_BAIDU_STD;
  options.connect_timeout_ms = kConnectTimeoutMs;
  options.timeout_ms = kSessionGrantTimeoutMs;
  options.max_retry = 0;
  if (rpc_channel_.Init(address.c_str(), &options) != 0) {
    throw std::runtime_error("bad Caracal server address " + address);
  }
  brpc::Controller cntl;
  brpc::StreamId id = brpc::INVALID_STREAM_ID;
  const brpc::StreamOptions stream_options = stream_.Options();
  if (brpc::StreamCreate(&id, cntl, &stream_options) != 0) {
    throw std::runtime_error("cannot create a stream to " + address);
  }
  stream_.Attach(id);
  pb::Caracal_Stub stub(&rpc_channel_);
  pb::ConnectRequest request;
  request.set_index(index);
  request.set_replaces(replaces);
  pb::ConnectResponse response;
  stub.Connect(&cntl, &request, &response, nullptr);
  if (cntl.Failed()) {
    Stop();
    if (cntl.ErrorCode() == ENOENT) {
      throw IndexNotFound(cntl.ErrorText());
    }
    if (cntl.ErrorCode() == brpc::EREQUEST) {
      throw std::invalid_argument(cntl.ErrorText());
    }
    throw std::runtime_error("cannot connect to the Caracal server at " +
                             address + ": " + cntl.ErrorText());
  }
  session_token_ = response.session_token();
  writer_ = std::thread([this] { WriteRequests(); });
  try {
    mpc_link_ = MakeMpcLink(common::mpc::kClientRank, mpc_);
  } catch (...) {
    Stop();
    throw;
  }
}

RemoteServer::~RemoteServer() { Stop(); }

void RemoteServer::OnFrame(pb::Frame& frame) {
  if (frame.has_mpc()) {
    const std::string& value = frame.mpc().value();
    mpc_->OnMessage(frame.mpc().key(),
                    yacl::ByteContainerView(value.data(), value.size()));
    return;
  }
  if (frame.has_index_changed()) {
    if (on_index_changed_) {
      on_index_changed_();
    }
    return;
  }
  if (!frame.has_response()) {
    return;
  }
  try {
    channel_.SendResponse(FromProto(frame.response()));
  } catch (const std::invalid_argument& e) {
    try {
      channel_.SendResponse(ErrorResponse{e.what()});
    } catch (const ChannelClosed&) {
    }
  } catch (const ChannelClosed&) {
  }
}

void RemoteServer::WriteRequests() {
  while (true) {
    Request request;
    try {
      request = channel_.ReceiveRequest();
    } catch (const ChannelClosed&) {
      return;
    }
    pb::Frame frame;
    try {
      ToProto(request, *frame.mutable_request());
    } catch (const std::invalid_argument& e) {
      try {
        channel_.SendResponse(ErrorResponse{e.what()});
      } catch (const ChannelClosed&) {
        return;
      }
      continue;
    }
    if (!stream_.Write(frame)) {
      channel_.Close();
      return;
    }
  }
}

void RemoteServer::Stop() {
  channel_.Close();
  if (writer_.joinable()) {
    writer_.join();
  }
  stream_.Close();
  stream_.WaitClosed();
  mpc_->Abort();
}

}  // namespace caracal::client::rpc
