// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/rpc/channel.hpp"
#include "src/rpc/messages.hpp"
#include "src/data/cluster.hpp"
#include "src/mpc/session.hpp"
#include "src/utils/he_client.hpp"

namespace caracal::rpc {

// The client's half of the secret-shared centroid distance table (the
// result of private step 1). Row s is the list with shuffled ID labels[s].
struct CentroidShareTable {
  std::vector<std::uint32_t> labels;
  // The client's share of each row's squared distance, mod t. Added to the
  // server's share it gives the 8-bit quantized squared distance, +-2.
  std::vector<std::uint32_t> distance_shares;
  // Communication for this step.
  std::size_t bytes_sent = 0;
  std::size_t bytes_received = 0;
};

// Thrown when the server answers a request with an ErrorResponse.
class ServerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Asks a Server for data over a Channel. Each call sends one request and
// blocks until the server's response arrives.
//
// The client also owns its homomorphic-encryption instance (BFV, Panther's
// parameters), created with a fresh key pair at construction. Nothing is
// encrypted or sent with it yet.
//
// Every call throws ServerError if the server reports an error, and
// ChannelClosed if the channel closes before the response arrives. Calls from
// several threads are safe; they are sent one at a time.
class Client {
 public:
  // `channel` must outlive the client. `mpc_link` is the client's end of the
  // link used for secure two-party computation (rank mpc::kClientRank);
  // without it, SelectClusters() throws. Generates the client's HE key pair
  // with `he_params` (Panther's defaults unless given). Throws
  // std::invalid_argument if the parameters are unsupported.
  explicit Client(Channel& channel,
                  std::shared_ptr<yacl::link::Context> mpc_link = nullptr,
                  utils::BfvParams he_params = {});

  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  // The database's dimension, size, list count and nprobe.
  [[nodiscard]] DatabaseInfo Info();

  // API 1: IDs of the k nearest vectors to `query`, nearest first.
  [[nodiscard]] std::vector<data::VectorId> Search(
      std::span<const std::float32_t> query, std::size_t k);

  // API 2: the vectors with the given IDs, in the same order.
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const data::VectorId> ids);

  // Asks the server to stop; returns once the server acknowledges.
  void Shutdown();

  // Sends this client's HE public key to the server. Required once, before
  // CentroidDistanceShares().
  void RegisterHeKey();

  // Private step 1 (Panther step 2). Quantizes `query` to 8 bits, encrypts
  // each coordinate, and receives the client's half of the secret-shared
  // centroid distance table: decrypts the H2A ciphertexts to inner-product
  // shares and turns them into distance shares (||q||^2 - 2 * share mod t,
  // as in OpenPanther). Throws ServerError if no key is registered or the
  // query has the wrong dimension.
  [[nodiscard]] CentroidShareTable CentroidDistanceShares(
      std::span<const std::float32_t> query);

  // Private step 2 (Panther steps 3-4) on the query `table` came from: runs
  // ApproxTopK jointly with the server over the secret-shared distances
  // (num_bins bins, then down to nprobe) and returns the nprobe selected
  // labels (shuffled list IDs), opened to this client only. Throws
  // ServerError if the server rejects the request (then no joint computation
  // runs), std::logic_error without an MPC link.
  [[nodiscard]] std::vector<std::uint32_t> SelectClusters(
      const CentroidShareTable& table, std::size_t nprobe,
      std::size_t num_bins);

  // The client's HE instance (holds the secret key).
  [[nodiscard]] utils::HeClient& he() noexcept { return he_; }

 private:
  // Sends `request`, waits for the response, and returns it as a T.
  template <typename T>
  T Call(Request request);

  Channel& channel_;
  std::mutex mu_;  // one request in flight at a time
  utils::HeClient he_;
  // MPC: the link, and the session over it, created at the first joint step
  // (session setup is itself joint; see mpc::Session).
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<mpc::Session> mpc_;
};

}  // namespace caracal::rpc
