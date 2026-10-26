#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/common/pir/buckets.hpp"
#include "src/server/he/he.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/pir/pir.hpp"
#include "src/server/query/query.hpp"
#include "src/server/snapshot/index_handle.hpp"
#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server::query {

struct QueryServiceOptions {
  std::optional<std::size_t> nprobe = std::nullopt;
  std::optional<std::uint64_t> shuffle_seed = std::nullopt;
};

class QueryService {
 public:
  QueryService(const QueryService&) = delete;
  QueryService& operator=(const QueryService&) = delete;
  QueryService(QueryService&&) noexcept = default;
  QueryService& operator=(QueryService&&) noexcept = default;
  ~QueryService() = default;

  [[nodiscard]] static QueryService Open(const std::filesystem::path& path,
                                         QueryServiceOptions options = {});
  [[nodiscard]] std::vector<std::uint32_t> Search(
      std::span<const std::float32_t> query, std::size_t k) const;
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const std::uint32_t> ids) const;
  [[nodiscard]] snapshot::Snapshot NewSnapshot() const {
    return handle_.NewSnapshot();
  }
  [[nodiscard]] snapshot::EncryptedCentroidDistances CentroidDistanceShares(
      const snapshot::Snapshot& snapshot, const server::he::HeServer& he,
      std::span<const seal::Ciphertext> enc_query) const;
  [[nodiscard]] common::pir::PirParams pir_params() const;
  [[nodiscard]] const common::pir::BucketLayout& buckets() const;
  [[nodiscard]] common::pir::PirParams bucket_pir_params() const;
  [[nodiscard]] std::vector<server::pir::Answer> FetchLists(
      const server::pir::PirServer& pir, const snapshot::Snapshot& snapshot,
      std::span<const common::pir::EncodedSelector> selectors) const;
  [[nodiscard]] std::size_t dims() const noexcept { return shape_.dims; }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return shape_.num_vectors;
  }
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shape_.num_lists;
  }
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }

 private:
  QueryService(snapshot::IndexHandle handle, std::optional<std::size_t> nprobe);

  snapshot::IndexHandle handle_;
  query::IndexShape shape_;
  std::size_t nprobe_;
  std::optional<common::pir::PirParams> pir_params_;
  std::optional<common::pir::BucketLayout> buckets_;
};

}  // namespace caracal::server::query
