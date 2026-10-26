#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "seal/seal.h"
#include "src/common/mpc/secure_topk.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/protocol/messages.hpp"
#include "src/server/he/he.hpp"
#include "src/server/pir/pir.hpp"
#include "src/server/query/service.hpp"
#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server {

struct ClientSession {
  std::unique_ptr<server::he::HeServer> he;
  std::array<std::unique_ptr<server::he::HeServer>, 2> pir_he;
  std::unique_ptr<server::pir::PirServer> pir;
};

struct PendingQuery {
  snapshot::Snapshot snapshot;
  bool distances_done = false;
  std::vector<seal::Ciphertext> encrypted_query = {};
  std::vector<std::uint32_t> centroid_distance_shares = {};
  std::vector<std::uint32_t> labels = {};
  std::optional<common::mpc::SharedPairs> selected = std::nullopt;
  std::size_t nprobe = 0;
  std::vector<std::vector<std::uint32_t>> list_shares = {};
  std::optional<common::mpc::SharedPairs> nearest = std::nullopt;
};

class Server {
 public:
  Server(server::query::QueryService service,
         common::protocol::Channel& channel,
         std::shared_ptr<yacl::link::Context> mpc_link = nullptr);
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  std::size_t Run();
  void set_query_observer(std::function<void(const PendingQuery&)> observer) {
    query_observer_ = std::move(observer);
  }

 private:
  [[nodiscard]] common::protocol::Response Dispatch(
      const common::protocol::Request& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::InfoRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::SearchRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::GetVectorsRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::ShutdownRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::HelloRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::GoodbyeRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::BeginQueryRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::EndQueryRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::CentroidDistancesRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::SelectClustersRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::FetchListsRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::NearestPointsRequest& request);
  ClientSession& OpenSession();
  PendingQuery& OpenQuery();
  common::mpc::Session& Mpc();
  server::query::QueryService service_;
  common::protocol::Channel& channel_;
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<common::mpc::Session> mpc_;
  std::optional<ClientSession> session_;
  std::optional<PendingQuery> query_;
  std::function<void(const PendingQuery&)> query_observer_;
  std::function<void()> after_response_;
};

}  // namespace caracal::server
