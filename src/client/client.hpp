#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <variant>
#include <vector>

#include "src/client/he/he.hpp"
#include "src/client/pir/bucket_placement.hpp"
#include "src/client/pir/pir.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/pir/cuckoo_layout.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/protocol/messages.hpp"
#include "src/common/quant/quantizer.hpp"

namespace caracal::client {

struct CentroidShareTable {
  std::vector<std::uint32_t> labels;
  std::vector<std::uint32_t> distance_shares;
};

inline constexpr std::size_t kApproxTopKBinsPerCluster = 10;

class ServerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Client {
 public:
  Client(common::protocol::Channel& channel,
         std::shared_ptr<yacl::link::Context> mpc_link);
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  [[nodiscard]] common::protocol::DatabaseInfo Info();
  common::protocol::DatabaseInfo Hello();
  [[nodiscard]] std::vector<std::uint32_t> PrivateSearch(
      std::span<const std::float32_t> query, std::size_t k);

 private:
  template <typename T>
  T Call(common::protocol::Request request);
  void BeginQuery();
  void EndQuery();
  [[nodiscard]] CentroidShareTable CentroidDistanceShares(
      std::span<const std::float32_t> query);
  [[nodiscard]] std::vector<std::uint32_t> SelectClusters(
      const CentroidShareTable& table);
  [[nodiscard]] std::vector<std::vector<std::uint32_t>> FetchLists(
      std::span<const std::uint32_t> labels);
  [[nodiscard]] std::vector<std::uint32_t> NearestPoints(
      const std::vector<std::vector<std::uint32_t>>& lists, std::size_t k);
  common::protocol::Channel& channel_;
  std::mutex mu_;
  std::unique_ptr<const common::quant::Quantizer> quantizer_;
  client::he::HeClient he_;
  std::array<std::unique_ptr<client::he::HeClient>, 2> pir_he_;
  using Layout =
      std::variant<common::pir::BucketLayout, common::pir::CuckooLayout>;
  std::optional<Layout> buckets_;
  std::unique_ptr<client::pir::PirClient> pir_;
  std::optional<common::protocol::DatabaseInfo> info_;
  std::vector<std::uint32_t> query8_;
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<common::mpc::Session> mpc_;
};

}  // namespace caracal::client
