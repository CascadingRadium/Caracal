#include "src/client/grpc/remote_server.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "src/common/grpc/convert.hpp"
#include "src/common/mpc/session.hpp"

namespace caracal::client::grpc {

namespace {

namespace pb = common::grpc::pb;

using common::grpc::FromProto;
using common::grpc::MakeMpcLink;
using common::grpc::MpcChannel;
using common::grpc::ToProto;
using common::protocol::ChannelClosed;
using common::protocol::ErrorResponse;
using common::protocol::Request;

constexpr auto kConnectTimeout = std::chrono::seconds(10);
constexpr int kKeepaliveMs = 60 * 1000;
constexpr int kKeepaliveTimeoutMs = 20 * 1000;

}  // namespace

RemoteServer::RemoteServer(const std::string& address) {
  ::grpc::ChannelArguments args;
  args.SetMaxReceiveMessageSize(-1);
  args.SetMaxSendMessageSize(-1);
  args.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, kKeepaliveMs);
  args.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, kKeepaliveTimeoutMs);
  grpc_channel_ = ::grpc::CreateCustomChannel(
      address, ::grpc::InsecureChannelCredentials(), args);
  if (!grpc_channel_->WaitForConnected(std::chrono::system_clock::now() +
                                       kConnectTimeout)) {
    throw std::runtime_error("cannot reach the Caracal server at " + address);
  }
  stub_ = pb::Caracal::NewStub(grpc_channel_);
  stream_ = stub_->Connect(&context_);
  mpc_ = std::make_shared<MpcChannel>(
      [this](const std::string& key, yacl::ByteContainerView value) {
        pb::Frame frame;
        frame.mutable_mpc()->set_key(key);
        frame.mutable_mpc()->set_value(value.data(), value.size());
        return Write(frame);
      });
  reader_ = std::thread([this] { ReadFrames(); });
  writer_ = std::thread([this] { WriteRequests(); });
  try {
    mpc_link_ = MakeMpcLink(common::mpc::kClientRank, mpc_);
  } catch (...) {
    Stop();
    throw;
  }
}

RemoteServer::~RemoteServer() { Stop(); }

bool RemoteServer::Write(const pb::Frame& frame) {
  std::lock_guard lock(write_mu_);
  return stream_->Write(frame);
}

void RemoteServer::ReadFrames() {
  pb::Frame frame;
  while (stream_->Read(&frame)) {
    if (frame.has_mpc()) {
      const std::string& value = frame.mpc().value();
      mpc_->OnMessage(frame.mpc().key(),
                      yacl::ByteContainerView(value.data(), value.size()));
      continue;
    }
    if (!frame.has_response()) {
      continue;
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
  channel_.Close();
  mpc_->Abort();
}

void RemoteServer::WriteRequests() {
  while (true) {
    Request request;
    try {
      request = channel_.ReceiveRequest();
    } catch (const ChannelClosed&) {
      break;
    }
    pb::Frame frame;
    try {
      ToProto(request, *frame.mutable_request());
    } catch (const std::invalid_argument& e) {
      try {
        channel_.SendResponse(ErrorResponse{e.what()});
      } catch (const ChannelClosed&) {
        break;
      }
      continue;
    }
    if (!Write(frame)) {
      channel_.Close();
      break;
    }
  }
  std::lock_guard lock(write_mu_);
  (void)stream_->WritesDone();
}

void RemoteServer::Stop() {
  channel_.Close();
  if (writer_.joinable()) {
    writer_.join();
  }
  context_.TryCancel();
  if (reader_.joinable()) {
    reader_.join();
  }
  mpc_->Abort();
  const ::grpc::Status status = stream_->Finish();
  if (!status.ok() && status.error_code() != ::grpc::StatusCode::CANCELLED) {
    std::fprintf(stderr, "caracal: server closed the connection: %s\n",
                 status.error_message().c_str());
  }
}

}  // namespace caracal::client::grpc
