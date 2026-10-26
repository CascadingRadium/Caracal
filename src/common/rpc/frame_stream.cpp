#include "src/common/rpc/frame_stream.hpp"

#include <algorithm>
#include <cerrno>
#include <utility>

namespace caracal::common::rpc {

FrameStream::FrameStream(FrameHandler on_frame, ClosedHandler on_closed)
    : on_frame_(std::move(on_frame)), on_closed_(std::move(on_closed)) {}

FrameStream::~FrameStream() {
  Close();
  WaitClosed();
}

brpc::StreamOptions FrameStream::Options() {
  brpc::StreamOptions options;
  options.handler = this;
  options.max_buf_size = kStreamWindowBytes;
  return options;
}

void FrameStream::Attach(brpc::StreamId id) {
  std::lock_guard lock(state_mu_);
  id_ = id;
  attached_ = true;
}

bool FrameStream::Write(const pb::Frame& frame) {
  std::string bytes;
  if (!frame.SerializeToString(&bytes)) {
    return false;
  }
  std::lock_guard lock(write_mu_);
  std::size_t offset = 0;
  do {
    const std::size_t size = std::min(kChunkBytes, bytes.size() - offset);
    const bool last = offset + size == bytes.size();
    if (!WriteChunk(bytes.data() + offset, size, last)) {
      return false;
    }
    offset += size;
  } while (offset < bytes.size());
  return true;
}

void FrameStream::Close() {
  brpc::StreamId id = brpc::INVALID_STREAM_ID;
  {
    std::lock_guard lock(state_mu_);
    if (!attached_) {
      return;
    }
    id = id_;
  }
  brpc::StreamClose(id);
}

void FrameStream::WaitClosed() {
  std::unique_lock lock(state_mu_);
  closed_cv_.wait(lock, [&] { return closed_ || !attached_; });
}

int FrameStream::on_received_messages(brpc::StreamId,
                                      butil::IOBuf* const messages[],
                                      std::size_t size) {
  for (std::size_t i = 0; i < size; ++i) {
    butil::IOBuf& message = *messages[i];
    char last = 0;
    if (message.cutn(&last, 1) != 1) {
      continue;
    }
    message.append_to(&partial_);
    if (last == 0) {
      continue;
    }
    pb::Frame frame;
    const bool parsed = frame.ParseFromString(partial_);
    partial_.clear();
    if (!parsed) {
      Close();
      return 0;
    }
    on_frame_(frame);
  }
  return 0;
}

void FrameStream::on_idle_timeout(brpc::StreamId) {}

void FrameStream::on_closed(brpc::StreamId) {
  on_closed_();
  std::lock_guard lock(state_mu_);
  closed_ = true;
  closed_cv_.notify_all();
}

bool FrameStream::WriteChunk(const char* data, std::size_t size, bool last) {
  brpc::StreamId id = brpc::INVALID_STREAM_ID;
  {
    std::lock_guard lock(state_mu_);
    if (!attached_ || closed_) {
      return false;
    }
    id = id_;
  }
  butil::IOBuf chunk;
  chunk.push_back(last ? 1 : 0);
  chunk.append(data, size);
  while (true) {
    const int rc = brpc::StreamWrite(id, chunk);
    if (rc == 0) {
      return true;
    }
    if (rc != EAGAIN || brpc::StreamWait(id, nullptr) != 0) {
      return false;
    }
  }
}

}  // namespace caracal::common::rpc
