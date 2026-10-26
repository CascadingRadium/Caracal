#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <string>

#include "brpc/stream.h"
#include "src/common/rpc/caracal.pb.h"

namespace caracal::common::rpc {

inline constexpr std::size_t kChunkBytes = 1 << 20;
inline constexpr int kStreamWindowBytes = 16 << 20;

class FrameStream final : public brpc::StreamInputHandler {
 public:
  using FrameHandler = std::function<void(pb::Frame& frame)>;
  using ClosedHandler = std::function<void()>;

  FrameStream(FrameHandler on_frame, ClosedHandler on_closed);
  ~FrameStream() override;
  FrameStream(const FrameStream&) = delete;
  FrameStream& operator=(const FrameStream&) = delete;

  [[nodiscard]] brpc::StreamOptions Options();
  void Attach(brpc::StreamId id);
  bool Write(const pb::Frame& frame);
  void Close();
  void WaitClosed();
  int on_received_messages(brpc::StreamId id, butil::IOBuf* const messages[],
                           std::size_t size) override;
  void on_idle_timeout(brpc::StreamId id) override;
  void on_closed(brpc::StreamId id) override;

 private:
  bool WriteChunk(const char* data, std::size_t size, bool last);
  FrameHandler on_frame_;
  ClosedHandler on_closed_;
  std::mutex write_mu_;
  std::mutex state_mu_;
  std::condition_variable closed_cv_;
  brpc::StreamId id_ = brpc::INVALID_STREAM_ID;
  bool attached_ = false;
  bool closed_ = false;
  std::string partial_;
};

}  // namespace caracal::common::rpc
