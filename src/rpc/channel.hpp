// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "src/rpc/messages.hpp"

namespace caracal::rpc {

// Thrown by a Channel operation once the channel is closed.
class ChannelClosed : public std::runtime_error {
 public:
  ChannelClosed() : std::runtime_error("channel closed") {}
};

namespace detail {

// A FIFO queue whose Pop() blocks until an item arrives or the queue closes.
template <typename T>
class BlockingQueue {
 public:
  // Throws ChannelClosed if the queue is closed.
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

  // Blocks until an item is available. After Close(), still returns items
  // queued before it, then throws ChannelClosed.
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

// An in-process, bidirectional message channel between one Client and one
// Server, standing in for a network connection. Requests flow client ->
// server and responses server -> client, each in FIFO order. Receives block
// until a message arrives.
//
// Close() ends the channel for both directions: sends then throw
// ChannelClosed, and receives throw it once the messages already queued are
// drained. Either side should close the channel if it fails, so the other
// side is never left blocked.
//
// Thread-safe. Not copyable or movable, since both sides hold references.
class Channel {
 public:
  Channel() = default;
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;

  // Client side.
  void SendRequest(Request request) { requests_.Push(std::move(request)); }
  [[nodiscard]] Response ReceiveResponse() { return responses_.Pop(); }

  // Server side.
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

}  // namespace caracal::rpc
