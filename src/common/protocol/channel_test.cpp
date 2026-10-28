#include "src/common/protocol/channel.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <variant>

#include "src/testing/check.hpp"

namespace {

using namespace caracal::common::protocol;
using namespace std::chrono_literals;

void TestFifoOrder() {
  Channel channel;
  for (std::size_t k = 1; k <= 3; ++k) {
    channel.SendRequest(NearestPointsRequest{k});
  }
  for (std::size_t k = 1; k <= 3; ++k) {
    const Request r = channel.ReceiveRequest();
    EXPECT(std::get<NearestPointsRequest>(r).k == k);
  }
}

void TestDirectionsAreIndependent() {
  Channel channel;
  channel.SendRequest(InfoRequest{});
  channel.SendResponse(HelloResponse{});
  EXPECT(std::holds_alternative<HelloResponse>(channel.ReceiveResponse()));
  EXPECT(std::holds_alternative<InfoRequest>(channel.ReceiveRequest()));
}

void TestReceiveBlocksUntilSend() {
  Channel channel;
  std::atomic<bool> sent{false};
  std::atomic<bool> received_before_send{false};

  std::thread receiver([&] {
    const Response r = channel.ReceiveResponse();
    received_before_send = !sent.load();
    EXPECT(std::get<SelectClustersResponse>(r).rows == 2);
  });
  std::this_thread::sleep_for(50ms);
  sent = true;
  channel.SendResponse(SelectClustersResponse{2});
  receiver.join();
  EXPECT(!received_before_send);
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
  EXPECT(got_closed);
}

void TestCloseDrainsThenThrows() {
  Channel channel;
  channel.SendResponse(HelloResponse{});
  channel.Close();
  EXPECT(std::holds_alternative<HelloResponse>(channel.ReceiveResponse()));

  bool threw = false;
  try {
    (void)channel.ReceiveResponse();
  } catch (const ChannelClosed&) {
    threw = true;
  }
  EXPECT(threw);

  threw = false;
  try {
    channel.SendRequest(InfoRequest{});
  } catch (const ChannelClosed&) {
    threw = true;
  }
  EXPECT(threw);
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
