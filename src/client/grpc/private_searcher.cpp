#include "src/client/grpc/private_searcher.hpp"

#include <exception>
#include <stdexcept>
#include <utility>

namespace caracal::client::grpc {

PrivateSearcher::PrivateSearcher(std::string server_address)
    : address_(std::move(server_address)) {}

PrivateSearcher::~PrivateSearcher() {
  std::lock_guard lock(mu_);
  if (client_ != nullptr) {
    try {
      client_->Goodbye();
    } catch (const std::exception&) {
    }
  }
  Drop();
}

common::protocol::DatabaseInfo PrivateSearcher::Connect() {
  std::lock_guard lock(mu_);
  if (client_ == nullptr) {
    ConnectLocked();
  }
  return info_;
}

std::vector<std::uint32_t> PrivateSearcher::Search(
    std::span<const std::float32_t> vector, std::size_t k) {
  std::lock_guard lock(mu_);
  if (client_ == nullptr) {
    ConnectLocked();
  }
  if (vector.size() != info_.dims) {
    throw std::invalid_argument("vector must have " +
                                std::to_string(info_.dims) + " dimensions");
  }
  if (k == 0 || k > info_.num_vectors) {
    throw std::invalid_argument("k must be between 1 and " +
                                std::to_string(info_.num_vectors));
  }
  try {
    return client_->PrivateSearch(vector, k);
  } catch (...) {
    Drop();
    throw;
  }
}

void PrivateSearcher::ConnectLocked() {
  try {
    remote_ = std::make_unique<RemoteServer>(address_);
    client_ = std::make_unique<caracal::client::Client>(remote_->channel(),
                                                        remote_->mpc_link());
    info_ = client_->Hello();
    const std::vector<std::float32_t> warm_up(info_.dims);
    (void)client_->PrivateSearch(warm_up, 1);
  } catch (...) {
    Drop();
    throw;
  }
}

void PrivateSearcher::Drop() {
  client_.reset();
  remote_.reset();
}

}  // namespace caracal::client::grpc
