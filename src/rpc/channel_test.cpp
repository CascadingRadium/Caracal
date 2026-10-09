// SPDX-License-Identifier: Apache-2.0
#include "src/rpc/channel.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <variant>

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using namespace caracal::rpc;
using namespace std::chrono_literals;

void TestFifoOrder() {
  Channel channel;
  for (std::size_t k = 1; k <= 3; ++k) {
    channel.SendRequest(SearchRequest{{}, k});
  }
  for (std::size_t k = 1; k <= 3; ++k) {
    const Request r = channel.ReceiveRequest();
    CHECK(std::get<SearchRequest>(r).k == k);
  }
}

void TestDirectionsAreIndependent() {
  Channel channel;
  channel.SendRequest(InfoRequest{});
  channel.SendResponse(ShutdownResponse{});
  CHECK(std::holds_alternative<ShutdownResponse>(channel.ReceiveResponse()));
  CHECK(std::holds_alternative<InfoRequest>(channel.ReceiveRequest()));
}

void TestReceiveBlocksUntilSend() {
  Channel channel;
  std::atomic<bool> sent{false};
  std::atomic<bool> received_before_send{false};

  std::thread receiver([&] {
    const Response r = channel.ReceiveResponse();
    received_before_send = !sent.load();
    CHECK(std::get<SearchResponse>(r).ids.size() == 2);
  });
  std::this_thread::sleep_for(50ms);
  sent = true;
  channel.SendResponse(SearchResponse{{4, 2}});
  receiver.join();
  CHECK(!received_before_send);
}

void TestCloseWakesBlockedReceiver() {
  Channel channel;
  std::atomic<bool> got_closed{false};
  std::thread receiver([&] {
    try {
      (void)channel.ReceiveRequest();
    } catch (const ChannelClosed&) {
      got_closed = true;
    }
  });
  std::this_thread::sleep_for(50ms);
  channel.Close();
  receiver.join();
  CHECK(got_closed);
}

void TestCloseDrainsThenThrows() {
  Channel channel;
  channel.SendResponse(ShutdownResponse{});
  channel.Close();
  CHECK(std::holds_alternative<ShutdownResponse>(channel.ReceiveResponse()));

  bool threw = false;
  try {
    (void)channel.ReceiveResponse();
  } catch (const ChannelClosed&) {
    threw = true;
  }
  CHECK(threw);

  threw = false;
  try {
    channel.SendRequest(InfoRequest{});
  } catch (const ChannelClosed&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  TestFifoOrder();
  TestDirectionsAreIndependent();
  TestReceiveBlocksUntilSend();
  TestCloseWakesBlockedReceiver();
  TestCloseDrainsThenThrows();
  std::puts("channel_test: all checks passed");
  return 0;
}
