#include "src/server/rpc/search_server.hpp"

#include <sys/stat.h>

#include <cerrno>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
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

ino_t InodeOf(const std::filesystem::path& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 ? st.st_ino : 0;
}

void Answer(Channel& channel, Response response) {
  try {
    channel.SendResponse(std::move(response));
  } catch (const ChannelClosed&) {
  }
}

}  // namespace

class Session {
 public:
  Session(QueryService service, std::function<QueryService()> reopen)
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
        server_(std::move(service), std::move(reopen), channel_,
                MakeMpcLink(common::mpc::kServerRank, mpc_)) {}

  [[nodiscard]] FrameStream& stream() noexcept { return stream_; }
  void NotifyIndexChanged() {
    server_.IndexChanged();
    const std::lock_guard lock(notify_mu_);
    if (!responded_) {
      notify_pending_ = true;
      return;
    }
    WriteIndexChanged();
  }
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
      ToProto(response, *frame.mutable_response());
      if (!stream_.Write(frame)) {
        channel_.Close();
        return;
      }
      const std::lock_guard lock(notify_mu_);
      if (!responded_) {
        responded_ = true;
        if (notify_pending_) {
          WriteIndexChanged();
        }
      }
    }
  }
  void WriteIndexChanged() {
    pb::Frame frame;
    frame.mutable_index_changed();
    (void)stream_.Write(frame);
  }
  Channel channel_;
  std::mutex notify_mu_;
  bool responded_ = false;
  bool notify_pending_ = false;
  std::shared_ptr<MpcChannel> mpc_;
  FrameStream stream_;
  server::Server server_;
};

SearchServer::SearchServer(store::IndexStore& store,
                           query::QueryServiceOptions options,
                           std::chrono::milliseconds slot_wait)
    : store_(store), options_(options), slot_wait_(slot_wait) {}

SearchServer::~SearchServer() {
  const std::lock_guard lock(threads_mu_);
  for (Running& running : threads_) {
    running.thread.join();
  }
}

void SearchServer::Connect(google::protobuf::RpcController* controller,
                           const pb::ConnectRequest* request,
                           pb::ConnectResponse* response,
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
  const ino_t opened = InodeOf(index);
  std::unique_ptr<Session> session;
  try {
    session = std::make_unique<Session>(
        QueryService::Open(index, options_), [this, name = request->index()] {
          return QueryService::Open(store_.IndexFile(name), options_);
        });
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
  Session* const raw = session.get();
  const std::uint64_t watch =
      store_.Watch(request->index(), [raw] { raw->NotifyIndexChanged(); });
  if (InodeOf(index) != opened) {
    raw->NotifyIndexChanged();
  }
  auto finished = std::make_shared<std::atomic<bool>>(false);
  const std::lock_guard lock(threads_mu_);
  std::erase_if(threads_, [](Running& running) {
    if (!running.done->load()) {
      return false;
    }
    running.thread.join();
    return true;
  });
  threads_.push_back(
      {std::thread(&SearchServer::Serve, this, std::move(session), watch,
                   std::string(butil::endpoint2str(cntl.remote_side()).c_str()),
                   finished),
       finished});
}

bool SearchServer::AcquireSlot() {
  std::unique_lock lock(slot_mu_);
  const auto deadline = std::chrono::steady_clock::now() + slot_wait_;
  while (live_) {
    const auto left = std::chrono::duration_cast<std::chrono::microseconds>(
        deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      return false;
    }
    slot_cv_.wait_for(lock, left.count());
  }
  live_ = true;
  return true;
}

void SearchServer::ReleaseSlot() {
  std::unique_lock lock(slot_mu_);
  live_ = false;
  slot_cv_.notify_all();
}

void SearchServer::Serve(std::unique_ptr<Session> session, std::uint64_t watch,
                         std::string peer,
                         std::shared_ptr<std::atomic<bool>> done) {
  std::fprintf(stderr, "caracal: client %s connected\n", peer.c_str());
  try {
    session->Run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "caracal: session with %s failed: %s\n", peer.c_str(),
                 e.what());
  }
  store_.Unwatch(watch);
  session.reset();
  std::fprintf(stderr, "caracal: client %s disconnected\n", peer.c_str());
  ReleaseSlot();
  done->store(true);
}

}  // namespace caracal::server::rpc
