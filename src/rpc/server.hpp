// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "src/rpc/channel.hpp"
#include "src/rpc/messages.hpp"
#include "src/api/query_service.hpp"
#include "src/mpc/secure_topk.hpp"
#include "src/mpc/session.hpp"
#include "src/snapshot/snapshot.hpp"
#include "src/utils/he_server.hpp"

namespace caracal::rpc {

// Server-side state of the query in progress, kept between protocol steps.
struct PendingQuery {
  // The snapshot (and so the shuffle) the query runs against.
  snapshot::Snapshot snapshot;
  // The server's share of each row's squared centroid distance, mod t, in the
  // snapshot's shuffled order. Never sent to the client.
  std::vector<std::uint32_t> centroid_distance_shares;
  // Row labels (shuffled list IDs) as sent to the client.
  std::vector<std::uint32_t> labels = {};
  // After SelectClusters: the server's shares of the selected rows' distances
  // and labels. The client holds the other halves (and the opened labels).
  std::optional<mpc::SharedPairs> selected = std::nullopt;
};

// Owns the database and answers a client's requests over a Channel.
class Server {
 public:
  // Takes ownership of the database. `channel` must outlive the server.
  // `mpc_link` is the server's end of the link used for secure two-party
  // computation (rank mpc::kServerRank); without it, requests that need it
  // are answered with an error.
  Server(api::QueryService service, Channel& channel,
         std::shared_ptr<yacl::link::Context> mpc_link = nullptr);

  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  // Answers requests in arrival order until it receives a ShutdownRequest
  // (which it acknowledges) or the channel closes. A request that fails, for
  // example a query of the wrong dimension, is answered with an ErrorResponse
  // and does not stop the server. Returns the number of requests answered.
  std::size_t Run();

  [[nodiscard]] const api::QueryService& service() const noexcept { return service_; }

  // The server's state for the latest private query, if any. Server-side
  // only: tests and demos read it to check the protocol's output.
  [[nodiscard]] const std::optional<PendingQuery>& pending() const noexcept {
    return pending_;
  }

 private:
  [[nodiscard]] Response Handle(const Request& request);
  [[nodiscard]] Response HandleCentroidDistances(
      const CentroidDistancesRequest& request);
  [[nodiscard]] Response HandleSelectClusters(
      const SelectClustersRequest& request);
  mpc::Session& Mpc();

  api::QueryService service_;
  Channel& channel_;
  std::unique_ptr<utils::HeServer> he_;  // set by RegisterHeKeyRequest
  // MPC: the link, and the session over it, created at the first joint step
  // (session setup is itself joint; see mpc::Session).
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<mpc::Session> mpc_;
  std::optional<PendingQuery> pending_;
  // Work to run after the current response is sent (the server's half of a
  // joint computation the client starts once it has the response).
  std::function<void()> after_response_;
};

}  // namespace caracal::rpc
