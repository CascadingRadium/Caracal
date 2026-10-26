#include "src/common/grpc/mpc_channel.hpp"

#include <chrono>
#include <utility>
#include <vector>

#include "yacl/base/exception.h"

namespace caracal::common::grpc {

namespace {

class NoReceiverLoop final : public yacl::link::transport::IReceiverLoop {
 public:
  void Stop() override {}
};

}  // namespace

MpcChannel::MpcChannel(Sender sender) : sender_(std::move(sender)) {}

void MpcChannel::SendAsync(const std::string& key,
                           yacl::ByteContainerView value) {
  SendImpl(key, value);
}

void MpcChannel::SendAsync(const std::string& key, yacl::Buffer&& value) {
  SendImpl(key, value);
}

void MpcChannel::SendAsyncThrottled(const std::string& key,
                                    yacl::Buffer&& value) {
  SendImpl(key, value);
}

void MpcChannel::SendAsyncThrottled(const std::string& key,
                                    yacl::ByteContainerView value) {
  SendImpl(key, value);
}

void MpcChannel::Send(const std::string& key, yacl::ByteContainerView value) {
  SendImpl(key, value);
}

yacl::Buffer MpcChannel::Recv(const std::string& key) {
  std::unique_lock lock(mu_);
  yacl::Buffer value;
  bool found = false;
  const bool woke =
      cv_.wait_for(lock, std::chrono::milliseconds(recv_timeout_ms_), [&] {
        const auto it = messages_.find(key);
        if (it == messages_.end()) {
          return closed_;
        }
        value = std::move(it->second);
        messages_.erase(it);
        found = true;
        return true;
      });
  if (!woke) {
    YACL_THROW_IO_ERROR("MPC message timed out, key={}", key);
  }
  if (!found) {
    YACL_THROW_IO_ERROR("MPC link closed, key={}", key);
  }
  return value;
}

void MpcChannel::OnMessage(const std::string& key,
                           yacl::ByteContainerView value) {
  {
    std::lock_guard lock(mu_);
    messages_.emplace(key, yacl::Buffer(value.data(), value.size()));
  }
  cv_.notify_all();
}

void MpcChannel::SetRecvTimeout(std::uint64_t timeout_ms) {
  std::lock_guard lock(mu_);
  recv_timeout_ms_ = timeout_ms;
}

std::uint64_t MpcChannel::GetRecvTimeout() const {
  std::lock_guard lock(mu_);
  return recv_timeout_ms_;
}

void MpcChannel::WaitLinkTaskFinish() {}

void MpcChannel::Abort() {
  {
    std::lock_guard lock(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}

void MpcChannel::SetThrottleWindowSize(std::size_t) {}

void MpcChannel::TestSend(std::uint32_t) {}

void MpcChannel::TestRecv() {}

void MpcChannel::SetChunkParallelSendSize(std::size_t) {}

void MpcChannel::SendImpl(const std::string& key,
                          yacl::ByteContainerView value) {
  {
    std::lock_guard lock(mu_);
    if (closed_) {
      YACL_THROW_IO_ERROR("MPC link closed, key={}", key);
    }
  }
  if (!sender_(key, value)) {
    YACL_THROW_IO_ERROR("MPC peer disconnected, key={}", key);
  }
}

std::shared_ptr<yacl::link::Context> MakeMpcLink(
    std::size_t rank, std::shared_ptr<MpcChannel> channel) {
  yacl::link::ContextDesc desc;
  desc.id = "caracal";
  desc.recv_timeout_ms = channel->GetRecvTimeout();
  for (std::size_t party = 0; party < 2; ++party) {
    desc.parties.push_back({"caracal_party_" + std::to_string(party), "grpc"});
  }
  std::vector<std::shared_ptr<yacl::link::transport::IChannel>> channels(2);
  channels[1 - rank] = std::move(channel);
  auto link = std::make_shared<yacl::link::Context>(
      desc, rank, std::move(channels), std::make_shared<NoReceiverLoop>());
  link->ConnectToMesh();
  return link;
}

}  // namespace caracal::common::grpc
