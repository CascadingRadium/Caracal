#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/server/he/he.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/index.hpp"
#include "src/server/pir/pir.hpp"
#include "src/server/query/query.hpp"

namespace caracal::server::snapshot {

struct QuantizedCentroids {
  std::size_t dims = 0;
  std::vector<std::uint32_t> values;
  std::vector<std::uint64_t> norms;
};

struct EncryptedCentroidDistances {
  std::vector<seal::Ciphertext> for_client;
  std::vector<std::uint32_t> labels;
  std::vector<std::uint32_t> server_shares;
};

class Snapshot {
 public:
  Snapshot(std::shared_ptr<const index::Index> index,
           std::shared_ptr<const QuantizedCentroids> quantized,
           std::vector<std::uint32_t> shuffled_to_real,
           std::vector<std::uint32_t> row_labels);

  [[nodiscard]] query::IndexShape shape() const noexcept {
    return index_->shape();
  }
  [[nodiscard]] EncryptedCentroidDistances encrypted_centroid_distances(
      const server::he::HeServer& he,
      const query::EncryptedQuery& enc_query) const;
  [[nodiscard]] std::optional<common::pir::PirParams> pir_params() const;
  [[nodiscard]] server::pir::Answer pir_select_bucket(
      const server::pir::PirServer& pir,
      const common::pir::EncodedSelector& selector,
      std::span<const std::uint32_t> bucket_labels) const;

 private:
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shuffled_to_real_.size();
  }
  [[nodiscard]] std::size_t real_list_id(std::size_t shuffled_id) const;
  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::vector<std::uint32_t> shuffled_to_real_;
  std::vector<std::uint32_t> row_labels_;
};

}  // namespace caracal::server::snapshot
