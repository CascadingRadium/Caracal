#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "src/common/protocol/messages.hpp"

namespace caracal::common::protocol {

class ChannelClosed : public std::runtime_error {
 public:
  ChannelClosed() : std::runtime_error("channel closed") {}
};

namespace detail {

template <typename T>
class BlockingQueue {
 public:
  void Push(T value) {
    {
      std::lock_guard lock(mu_);
      if (closed_) {
        throw ChannelClosed();
      }
      items_.push_back(std::move(value));
    }
    cv_.notify_one();
  }
  T Pop() {
    std::unique_lock lock(mu_);
    cv_.wait(lock, [&] { return closed_ || !items_.empty(); });
    if (items_.empty()) {
      throw ChannelClosed();
    }
    T value = std::move(items_.front());
    items_.pop_front();
    return value;
  }
  void Close() {
    {
      std::lock_guard lock(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<T> items_;
  bool closed_ = false;
};

}  // namespace detail

class Channel {
 public:
  Channel() = default;
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;

  void SendRequest(Request request) { requests_.Push(std::move(request)); }
  [[nodiscard]] Response ReceiveResponse() { return responses_.Pop(); }
  [[nodiscard]] Request ReceiveRequest() { return requests_.Pop(); }
  void SendResponse(Response response) { responses_.Push(std::move(response)); }
  void Close() {
    requests_.Close();
    responses_.Close();
  }

 private:
  detail::BlockingQueue<Request> requests_;
  detail::BlockingQueue<Response> responses_;
};

}  // namespace caracal::common::protocol
