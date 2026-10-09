// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/data/cluster.hpp"
#include "src/mpc/session.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/rpc/channel.hpp"
#include "src/rpc/messages.hpp"
#include "src/snapshot/pir_layout.hpp"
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

// The client's half of one list fetched by private step 3 (PIR). Added to
// the server's half mod 2^12 it gives the list's packed values (laid out as
// Client::pir_layout()), +-1 per value.
struct ListShare {
  std::vector<std::uint32_t> shares;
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
// The client also owns its homomorphic-encryption instances, each created
// with a fresh key pair at construction: one for distances (BFV, Panther's
// parameters) and one per PIR layer (pir::PirHeParams). Only public keys
// ever leave it, in Hello.
//
// Private queries follow the lifecycle in messages.hpp: Hello, then
// BeginQuery / steps / EndQuery for each query, then Goodbye.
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

  // Opens a session. Asks for the public parameters (Info), sets up PIR for
  // that database, and sends the server this client's public keys: the
  // distance key, and per PIR layer the public key and the Galois keys the
  // server needs to expand selectors. Returns the database's info. Throws
  // ServerError if a session is already open or the database does not
  // support PIR.
  DatabaseInfo Hello();

  // Closes the session; the server drops the keys and any open query.
  void Goodbye();

  // Starts a query (the server takes a fresh shuffle) / ends it (the server
  // destroys the query's snapshot and shares). Throw ServerError out of
  // order (see messages.hpp).
  void BeginQuery();
  void EndQuery();

  // Private step 1 (Panther step 2) of the open query. Quantizes `query` to
  // 8 bits, encrypts each coordinate, and receives the client's half of the
  // secret-shared centroid distance table: decrypts the H2A ciphertexts to
  // inner-product shares and turns them into distance shares
  // (||q||^2 - 2 * share mod t, as in OpenPanther). Throws ServerError
  // outside a query, if the step already ran in it, or if the query has the
  // wrong dimension.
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

  // Private step 3 (Panther step 5, one list) of the open query: fetches the
  // list with shuffled label `label` (one SelectClusters returned) by PIR.
  // Sends only the encoded selector; returns this client's share of the
  // list. Throws std::logic_error before Hello, std::out_of_range if
  // label >= num_lists, ServerError before SelectClusters or after nprobe
  // lists.
  [[nodiscard]] ListShare SelectSingle(std::uint32_t label);

  // The PIR element layout of this session's database, to read ListShares.
  // Throws std::logic_error before Hello.
  [[nodiscard]] const snapshot::PirLayout& pir_layout() const;

  // The client's HE instance for distances (holds the secret key).
  [[nodiscard]] utils::HeClient& he() noexcept { return he_; }

 private:
  // Sends `request`, waits for the response, and returns it as a T.
  template <typename T>
  T Call(Request request);

  Channel& channel_;
  std::mutex mu_;  // one request in flight at a time
  utils::HeClient he_;
  // PIR: an HE block per layer (made at construction), and the PIR client
  // and layout for the session's database (set by Hello).
  std::array<std::unique_ptr<utils::HeClient>, 2> pir_he_;
  std::unique_ptr<pir::PirClient> pir_;
  snapshot::PirLayout pir_layout_;
  // MPC: the link, and the session over it, created at the first joint step
  // (session setup is itself joint; see mpc::Session).
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<mpc::Session> mpc_;
};

}  // namespace caracal::rpc
