#include "src/server/rpc/search_server.hpp"

#include <cerrno>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "brpc/closure_guard.h"
#include "brpc/controller.h"
#include "brpc/errno.pb.h"
#include "butil/endpoint.h"
#include "src/common/mpc/session.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/rpc/convert.hpp"
#include "src/common/rpc/frame_stream.hpp"
#include "src/common/rpc/mpc_channel.hpp"
#include "src/server/server.hpp"

namespace caracal::server::rpc {

namespace {

namespace pb = common::rpc::pb;

using common::protocol::Channel;
using common::protocol::ChannelClosed;
using common::protocol::ErrorResponse;
using common::protocol::Response;
using common::rpc::FrameStream;
using common::rpc::FromProto;
using common::rpc::MakeMpcLink;
using common::rpc::MpcChannel;
using common::rpc::ToProto;
using server::query::QueryService;

void Answer(Channel& channel, Response response) {
  try {
    channel.SendResponse(std::move(response));
  } catch (const ChannelClosed&) {
  }
}

}  // namespace

class Session {
 public:
  explicit Session(QueryService service)
      : mpc_(std::make_shared<MpcChannel>(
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
                }),
        server_(std::move(service), channel_,
                MakeMpcLink(common::mpc::kServerRank, mpc_)) {}

  [[nodiscard]] FrameStream& stream() noexcept { return stream_; }
  void Run() {
    std::thread responder([this] { RespondLoop(); });
    (void)server_.Run();
    channel_.Close();
    mpc_->Abort();
    responder.join();
    stream_.Close();
    stream_.WaitClosed();
  }

 private:
  void OnFrame(pb::Frame& frame) {
    if (frame.has_mpc()) {
      const std::string& value = frame.mpc().value();
      mpc_->OnMessage(frame.mpc().key(),
                      yacl::ByteContainerView(value.data(), value.size()));
      return;
    }
    if (!frame.has_request()) {
      return;
    }
    try {
      channel_.SendRequest(FromProto(frame.request()));
    } catch (const std::invalid_argument& e) {
      Answer(channel_, ErrorResponse{e.what()});
    } catch (const ChannelClosed&) {
    }
  }
  void RespondLoop() {
    while (true) {
      Response response;
      try {
        response = channel_.ReceiveResponse();
      } catch (const ChannelClosed&) {
        return;
      }
      pb::Frame frame;
      try {
        ToProto(response, *frame.mutable_response());
      } catch (const std::invalid_argument& e) {
        ToProto(ErrorResponse{e.what()}, *frame.mutable_response());
      }
      if (!stream_.Write(frame)) {
        channel_.Close();
        return;
      }
    }
  }
  Channel channel_;
  std::shared_ptr<MpcChannel> mpc_;
  FrameStream stream_;
  server::Server server_;
};

SearchServer::SearchServer(const store::IndexStore& store,
                           query::QueryServiceOptions options,
                           std::chrono::milliseconds slot_wait)
    : store_(store), options_(options), slot_wait_(slot_wait) {}

SearchServer::~SearchServer() {
  if (session_thread_.joinable()) {
    session_thread_.join();
  }
}

void SearchServer::Connect(google::protobuf::RpcController* controller,
                           const pb::ConnectRequest* request,
                           pb::ConnectResponse*,
                           google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  auto& cntl = *static_cast<brpc::Controller*>(controller);
  std::filesystem::path index;
  try {
    index = store_.IndexFile(request->index());
  } catch (const store::IndexNotFound& e) {
    cntl.SetFailed(ENOENT, "%s", e.what());
    return;
  } catch (const std::invalid_argument& e) {
    cntl.SetFailed(brpc::EREQUEST, "%s", e.what());
    return;
  }
  if (!AcquireSlot()) {
    cntl.SetFailed(brpc::ELIMIT, "the server is serving another client");
    return;
  }
  std::unique_ptr<Session> session;
  try {
    session = std::make_unique<Session>(QueryService::Open(index, options_));
  } catch (const std::exception& e) {
    ReleaseSlot();
    cntl.SetFailed(brpc::EINTERNAL, "%s", e.what());
    return;
  }
  brpc::StreamId id = brpc::INVALID_STREAM_ID;
  const brpc::StreamOptions stream_options = session->stream().Options();
  if (brpc::StreamAccept(&id, cntl, &stream_options) != 0) {
    ReleaseSlot();
    cntl.SetFailed(brpc::EREQUEST, "the request carries no stream");
    return;
  }
  session->stream().Attach(id);
  if (session_thread_.joinable()) {
    session_thread_.join();
  }
  session_thread_ =
      std::thread(&SearchServer::Serve, this, std::move(session),
                  std::string(butil::endpoint2str(cntl.remote_side()).c_str()));
}

bool SearchServer::AcquireSlot() {
  const auto deadline = std::chrono::steady_clock::now() + slot_wait_;
  std::unique_lock lock(slot_mu_);
  while (busy_) {
    const auto left = std::chrono::duration_cast<std::chrono::microseconds>(
        deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      return false;
    }
    slot_cv_.wait_for(lock, left.count());
  }
  busy_ = true;
  return true;
}

void SearchServer::ReleaseSlot() {
  std::unique_lock lock(slot_mu_);
  busy_ = false;
  slot_cv_.notify_one();
}

void SearchServer::Serve(std::unique_ptr<Session> session, std::string peer) {
  std::fprintf(stderr, "caracal: client %s connected\n", peer.c_str());
  try {
    session->Run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "caracal: session with %s failed: %s\n", peer.c_str(),
                 e.what());
  }
  session.reset();
  std::fprintf(stderr, "caracal: client %s disconnected\n", peer.c_str());
  ReleaseSlot();
}

}  // namespace caracal::server::rpc
