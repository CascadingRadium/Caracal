#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <string>
#include <vector>

#include "src/client/client.hpp"
#include "src/common/protocol/messages.hpp"

namespace caracal::client::grpc {

class PrivateSearcher {
 public:
  explicit PrivateSearcher(std::string server_address);

  [[nodiscard]] common::protocol::DatabaseInfo Info() const;
  [[nodiscard]] std::vector<std::uint32_t> Search(
      std::span<const std::float32_t> vector, std::size_t k) const;

 private:
  std::string address_;
};

}  // namespace caracal::client::grpc
