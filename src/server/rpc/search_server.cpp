#include "src/server/grpc/caracal_service.hpp"

#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "src/common/grpc/convert.hpp"
#include "src/common/grpc/mpc_channel.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/server/server.hpp"

namespace caracal::server::grpc {

namespace {

namespace pb = common::grpc::pb;

using common::grpc::FromProto;
using common::grpc::MakeMpcLink;
using common::grpc::MpcChannel;
using common::grpc::ToProto;
using common::protocol::Channel;
using common::protocol::ChannelClosed;
using common::protocol::ErrorResponse;
using common::protocol::Response;

void Answer(Channel& channel, Response response) {
  try {
    channel.SendResponse(std::move(response));
  } catch (const ChannelClosed&) {
  }
}

}  // namespace

CaracalService::CaracalService(std::filesystem::path index,
                               caracal::server::QueryServiceOptions options,
                               std::chrono::milliseconds slot_wait)
    : index_(std::move(index)), options_(options), slot_wait_(slot_wait) {}

::grpc::Status CaracalService::Connect(
    ::grpc::ServerContext* context,
    ::grpc::ServerReaderWriter<pb::Frame, pb::Frame>* stream) {
  std::unique_lock slot(slot_, std::defer_lock);
  if (!slot.try_lock_for(slot_wait_)) {
    return {::grpc::StatusCode::RESOURCE_EXHAUSTED,
            "the server is serving another client"};
  }
  const std::string peer = context->peer();
  std::fprintf(stderr, "caracal: client %s connected\n", peer.c_str());
  ::grpc::Status status = ::grpc::Status::OK;
  try {
    Serve(*context, *stream);
  } catch (const std::exception& e) {
    status = {::grpc::StatusCode::INTERNAL, e.what()};
  }
  std::fprintf(stderr, "caracal: client %s disconnected\n", peer.c_str());
  return status;
}

void CaracalService::Serve(
    ::grpc::ServerContext& context,
    ::grpc::ServerReaderWriter<pb::Frame, pb::Frame>& stream) {
  std::mutex write_mu;
  const auto write = [&](const pb::Frame& frame) {
    std::lock_guard lock(write_mu);
    return stream.Write(frame);
  };
  Channel channel;
  auto mpc = std::make_shared<MpcChannel>(
      [&](const std::string& key, yacl::ByteContainerView value) {
        pb::Frame frame;
        frame.mutable_mpc()->set_key(key);
        frame.mutable_mpc()->set_value(value.data(), value.size());
        return write(frame);
      });
  caracal::server::Server server(
      caracal::server::QueryService::Open(index_, options_), channel,
      MakeMpcLink(common::mpc::kServerRank, mpc));

  std::thread worker([&] {
    (void)server.Run();
    channel.Close();
    mpc->Abort();
    context.TryCancel();
  });
  std::thread responder([&] {
    while (true) {
      Response response;
      try {
        response = channel.ReceiveResponse();
      } catch (const ChannelClosed&) {
        return;
      }
      pb::Frame frame;
      try {
        ToProto(response, *frame.mutable_response());
      } catch (const std::invalid_argument& e) {
        ToProto(ErrorResponse{e.what()}, *frame.mutable_response());
      }
      if (!write(frame)) {
        channel.Close();
        return;
      }
    }
  });

  pb::Frame frame;
  while (stream.Read(&frame)) {
    if (frame.has_mpc()) {
      const std::string& value = frame.mpc().value();
      mpc->OnMessage(frame.mpc().key(),
                     yacl::ByteContainerView(value.data(), value.size()));
      continue;
    }
    if (!frame.has_request()) {
      continue;
    }
    try {
      channel.SendRequest(FromProto(frame.request()));
    } catch (const std::invalid_argument& e) {
      Answer(channel, ErrorResponse{e.what()});
    } catch (const ChannelClosed&) {
      break;
    }
  }
  channel.Close();
  mpc->Abort();
  worker.join();
  responder.join();
}

}  // namespace caracal::server::grpc
