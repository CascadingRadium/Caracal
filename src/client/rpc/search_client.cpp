#include "src/client/grpc/private_searcher.hpp"

#include <stdexcept>
#include <utility>

#include "src/client/grpc/remote_server.hpp"

namespace caracal::client::grpc {

PrivateSearcher::PrivateSearcher(std::string server_address)
    : address_(std::move(server_address)) {}

common::protocol::DatabaseInfo PrivateSearcher::Info() const {
  RemoteServer remote(address_);
  caracal::client::Client client(remote.channel(), remote.mpc_link());
  return client.Info();
}

std::vector<std::uint32_t> PrivateSearcher::Search(
    std::span<const std::float32_t> vector, std::size_t k) const {
  RemoteServer remote(address_);
  caracal::client::Client client(remote.channel(), remote.mpc_link());
  const common::protocol::DatabaseInfo info = client.Info();
  if (vector.size() != info.dims) {
    throw std::invalid_argument("vector must have " +
                                std::to_string(info.dims) + " dimensions");
  }
  if (k == 0 || k > info.num_vectors) {
    throw std::invalid_argument("k must be between 1 and " +
                                std::to_string(info.num_vectors));
  }
  (void)client.Hello();
  return client.PrivateSearch(vector, k);
}

}  // namespace caracal::client::grpc
