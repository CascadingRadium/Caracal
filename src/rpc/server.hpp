// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "src/api/query_service.hpp"
#include "src/mpc/secure_topk.hpp"
#include "src/mpc/session.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/rpc/channel.hpp"
#include "src/rpc/messages.hpp"
#include "src/snapshot/snapshot.hpp"
#include "src/utils/he_server.hpp"

namespace caracal::rpc {

// Server-side state of one session, from Hello to Goodbye: the client's
// keys and what the server built from them.
struct ClientSession {
  // Distances (Panther step 2): the client's BFV public key.
  std::unique_ptr<utils::HeServer> he;
  // PIR (Panther step 5): one HE block per layer and the PIR server over
  // them, which holds the client's Galois keys. Declared after pir_he, which
  // it refers to.
  std::array<std::unique_ptr<utils::HeServer>, 2> pir_he;
  std::unique_ptr<pir::PirServer> pir;
};

// Server-side state of the query in progress, from BeginQuery to EndQuery.
// Never sent to the client.
struct PendingQuery {
  // The snapshot (and so the shuffle) every step of the query runs against.
  snapshot::Snapshot snapshot;
  // After CentroidDistances: the server's share of each row's squared
  // centroid distance, mod t, in the snapshot's shuffled order, and the row
  // labels (shuffled list IDs) as sent to the client.
  bool distances_done = false;
  std::vector<std::uint32_t> centroid_distance_shares = {};
  std::vector<std::uint32_t> labels = {};
  // After SelectClusters: the server's shares of the selected rows'
  // distances and labels (the client holds the other halves and the opened
  // labels), and how many were selected, which caps SelectSingle.
  std::optional<mpc::SharedPairs> selected = std::nullopt;
  std::size_t nprobe = 0;
  // After each SelectSingle, in request order: the server's share of the
  // list fetched (mod 2^12, laid out as QueryService::pir_layout()). The
  // server does not know which label each one is.
  std::vector<std::vector<std::uint32_t>> list_shares = {};
};

// Owns the database and answers a client's requests over a Channel,
// following the session and query lifecycle in messages.hpp.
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
  // example a query of the wrong dimension or a step out of order, is
  // answered with an ErrorResponse and does not stop the server. Returns the
  // number of requests answered.
  std::size_t Run();

  [[nodiscard]] const api::QueryService& service() const noexcept {
    return service_;
  }

  // True between Hello and Goodbye.
  [[nodiscard]] bool in_session() const noexcept {
    return session_.has_value();
  }

  // The query in progress, if any. Server-side only.
  [[nodiscard]] const std::optional<PendingQuery>& query() const noexcept {
    return query_;
  }

  // Called with the query's state at EndQuery, just before it is destroyed.
  // Server-side only: tests and demos use it to copy the server's half and
  // check the protocol's output. Set it before Run().
  void set_query_observer(std::function<void(const PendingQuery&)> observer) {
    query_observer_ = std::move(observer);
  }

 private:
  [[nodiscard]] Response Handle(const Request& request);
  [[nodiscard]] Response HandleHello(const HelloRequest& request);
  [[nodiscard]] Response HandleCentroidDistances(
      const CentroidDistancesRequest& request);
  [[nodiscard]] Response HandleSelectClusters(
      const SelectClustersRequest& request);
  [[nodiscard]] Response HandleSelectSingle(const SelectSingleRequest& request);
  // The open session / query; throw std::runtime_error if there is none.
  ClientSession& OpenSession();
  PendingQuery& OpenQuery();
  mpc::Session& Mpc();

  api::QueryService service_;
  Channel& channel_;
  // MPC: the link, and the session over it, created at the first joint step
  // (session setup is itself joint; see mpc::Session). Per connection.
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<mpc::Session> mpc_;
  std::optional<ClientSession> session_;
  std::optional<PendingQuery> query_;
  std::function<void(const PendingQuery&)> query_observer_;
  // Work to run after the current response is sent (the server's half of a
  // joint computation the client starts once it has the response).
  std::function<void()> after_response_;
};

}  // namespace caracal::rpc
