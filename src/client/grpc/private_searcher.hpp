#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdfloat>
#include <string>
#include <vector>

#include "src/client/client.hpp"
#include "src/client/grpc/remote_server.hpp"
#include "src/common/protocol/messages.hpp"

namespace caracal::client::grpc {

class PrivateSearcher {
 public:
  explicit PrivateSearcher(std::string server_address);
  ~PrivateSearcher();
  PrivateSearcher(const PrivateSearcher&) = delete;
  PrivateSearcher& operator=(const PrivateSearcher&) = delete;

  common::protocol::DatabaseInfo Connect();
  [[nodiscard]] std::vector<std::uint32_t> Search(
      std::span<const std::float32_t> vector, std::size_t k);

 private:
  void ConnectLocked();
  void Drop();
  std::string address_;
  std::mutex mu_;
  std::unique_ptr<RemoteServer> remote_;
  std::unique_ptr<caracal::client::Client> client_;
  common::protocol::DatabaseInfo info_;
};

}  // namespace caracal::client::grpc
