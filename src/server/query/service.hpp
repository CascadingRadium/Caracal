#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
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
  [[nodiscard]] snapshot::Snapshot NewSnapshot() const {
    return handle_.NewSnapshot();
  }
  [[nodiscard]] snapshot::EncryptedCentroidDistances CentroidDistanceShares(
      const snapshot::Snapshot& snapshot, const server::he::HeServer& he,
      std::span<const seal::Ciphertext> enc_query) const;
  [[nodiscard]] common::pir::PirParams pir_params() const;
  [[nodiscard]] common::pir::LayoutKind layout() const noexcept {
    return layout_;
  }
  [[nodiscard]] std::size_t num_buckets() const noexcept {
    return bucket_labels_.size();
  }
  [[nodiscard]] std::span<const std::uint32_t> bucket_labels(
      std::size_t bucket) const {
    return bucket_labels_.at(bucket);
  }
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
  std::size_t nprobe_ = 0;
  std::optional<common::pir::PirParams> pir_params_;
  common::pir::LayoutKind layout_ = common::pir::LayoutKind::kColoring;
  std::vector<std::vector<std::uint32_t>> bucket_labels_;
  std::size_t capacity_ = 0;
};

}  // namespace caracal::server::query
