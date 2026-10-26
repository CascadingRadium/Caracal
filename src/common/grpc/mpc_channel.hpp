#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "yacl/base/buffer.h"
#include "yacl/base/byte_container_view.h"
#include "yacl/link/context.h"
#include "yacl/link/transport/channel.h"

namespace caracal::common::grpc {

class MpcChannel final : public yacl::link::transport::IChannel {
 public:
  using Sender = std::function<bool(const std::string& key,
                                    yacl::ByteContainerView value)>;

  explicit MpcChannel(Sender sender);

  void SendAsync(const std::string& key,
                 yacl::ByteContainerView value) override;
  void SendAsync(const std::string& key, yacl::Buffer&& value) override;
  void SendAsyncThrottled(const std::string& key,
                          yacl::Buffer&& value) override;
  void SendAsyncThrottled(const std::string& key,
                          yacl::ByteContainerView value) override;
  void Send(const std::string& key, yacl::ByteContainerView value) override;
  [[nodiscard]] yacl::Buffer Recv(const std::string& key) override;
  void OnMessage(const std::string& key,
                 yacl::ByteContainerView value) override;
  void SetRecvTimeout(std::uint64_t timeout_ms) override;
  [[nodiscard]] std::uint64_t GetRecvTimeout() const override;
  void WaitLinkTaskFinish() override;
  void Abort() override;
  void SetThrottleWindowSize(std::size_t size) override;
  void TestSend(std::uint32_t timeout_ms) override;
  void TestRecv() override;
  void SetChunkParallelSendSize(std::size_t size) override;

 private:
  void SendImpl(const std::string& key, yacl::ByteContainerView value);
  Sender sender_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::unordered_map<std::string, yacl::Buffer> messages_;
  std::uint64_t recv_timeout_ms_ = 600 * 1000;
  bool closed_ = false;
};

[[nodiscard]] std::shared_ptr<yacl::link::Context> MakeMpcLink(
    std::size_t rank, std::shared_ptr<MpcChannel> channel);

}  // namespace caracal::common::grpc
