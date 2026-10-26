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
#include <vector>

#include "src/client/he/he.hpp"
#include "src/client/pir/bucket_placement.hpp"
#include "src/client/pir/pir.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/protocol/messages.hpp"
#include "src/common/quant/quantizer.hpp"

namespace caracal::client {

struct CentroidShareTable {
  std::vector<std::uint32_t> labels;
  std::vector<std::uint32_t> distance_shares;
  std::size_t bytes_sent = 0;
  std::size_t bytes_received = 0;
};

struct FetchedLists {
  std::vector<std::uint32_t> labels;
  std::vector<std::vector<std::uint32_t>> shares;
  std::size_t bytes_sent = 0;
  std::size_t bytes_received = 0;
};

inline constexpr std::size_t kApproxTopKBinsPerCluster = 10;

class ServerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Client {
 public:
  explicit Client(common::protocol::Channel& channel,
                  std::shared_ptr<yacl::link::Context> mpc_link = nullptr,
                  common::he::BfvParams he_params = {});
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  [[nodiscard]] common::protocol::DatabaseInfo Info();
  [[nodiscard]] std::vector<std::uint32_t> Search(
      std::span<const std::float32_t> query, std::size_t k);
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const std::uint32_t> ids);
  void Shutdown();
  common::protocol::DatabaseInfo Hello();
  void Goodbye();
  void BeginQuery();
  void EndQuery();
  [[nodiscard]] CentroidShareTable CentroidDistanceShares(
      std::span<const std::float32_t> query);
  [[nodiscard]] std::vector<std::uint32_t> SelectClusters(
      const CentroidShareTable& table, std::size_t nprobe,
      std::size_t num_bins);
  [[nodiscard]] std::vector<std::uint32_t> SelectClusters(
      const CentroidShareTable& table);
  [[nodiscard]] FetchedLists FetchLists(std::span<const std::uint32_t> labels);
  [[nodiscard]] std::vector<std::uint32_t> NearestPoints(
      const FetchedLists& lists, std::size_t k);
  [[nodiscard]] std::vector<std::uint32_t> PrivateSearch(
      std::span<const std::float32_t> query, std::size_t k);
  [[nodiscard]] const common::pir::PirParams& pir_params() const;
  [[nodiscard]] client::he::HeClient& he() noexcept { return he_; }

 private:
  template <typename T>
  T Call(common::protocol::Request request);
  common::protocol::Channel& channel_;
  std::mutex mu_;
  std::unique_ptr<const common::quant::Quantizer> quantizer_;
  client::he::HeClient he_;
  std::array<std::unique_ptr<client::he::HeClient>, 2> pir_he_;
  std::optional<common::pir::BucketLayout> buckets_;
  std::unique_ptr<client::pir::PirClient> pir_;
  std::optional<common::protocol::DatabaseInfo> info_;
  std::vector<std::uint32_t> query8_;
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<common::mpc::Session> mpc_;
};

}  // namespace caracal::client
