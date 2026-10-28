#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "seal/seal.h"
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
  bool selected = false;
  std::size_t nprobe = 0;
  std::vector<std::vector<std::uint32_t>> list_shares = {};
  bool nearest_done = false;
};

class Server {
 public:
  Server(server::query::QueryService service,
         std::function<server::query::QueryService()> reopen,
         common::protocol::Channel& channel,
         std::shared_ptr<yacl::link::Context> mpc_link);
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  void Run();
  void IndexChanged() noexcept;

 private:
  [[nodiscard]] common::protocol::Response Dispatch(
      const common::protocol::Request& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::InfoRequest& request);
  [[nodiscard]] common::protocol::Response Handle(
      const common::protocol::HelloRequest& request);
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
  void Refresh();
  server::query::QueryService service_;
  std::function<server::query::QueryService()> reopen_;
  std::atomic<bool> index_changed_ = false;
  common::protocol::Channel& channel_;
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<common::mpc::Session> mpc_;
  std::optional<ClientSession> session_;
  std::optional<PendingQuery> query_;
  std::function<void()> after_response_;
};

}  // namespace caracal::server
