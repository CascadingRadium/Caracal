#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <string>
#include <vector>

#include "src/client/client.hpp"

namespace caracal::client::rpc {

class SearchClient {
 public:
  explicit SearchClient(std::string server_address);

  [[nodiscard]] std::vector<std::uint32_t> Search(
      const std::string& index, std::span<const std::float32_t> vector,
      std::size_t k) const;

 private:
  std::string address_;
};

}  // namespace caracal::client::rpc
