#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/server/he_server.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/index.hpp"
#include "src/server/pir_server.hpp"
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
           std::vector<std::uint32_t> shuffled_to_real);

  [[nodiscard]] query::IndexShape shape() const noexcept {
    return index_->shape();
  }
  [[nodiscard]] std::size_t real_list_id(std::size_t shuffled_id) const;
  [[nodiscard]] EncryptedCentroidDistances encrypted_centroid_distances(
      const HeServer& he, const query::EncryptedQuery& enc_query) const;
  [[nodiscard]] std::optional<common::pir::PirParams> pir_params() const;
  [[nodiscard]] Answer pir_select_single(
      const PirServer& pir, const common::pir::EncodedSelector& selector) const;
  [[nodiscard]] Answer pir_select_bucket(
      const PirServer& pir, const common::pir::EncodedSelector& selector,
      std::span<const std::uint32_t> bucket_labels) const;
  [[nodiscard]] std::vector<std::uint32_t> pack_lists() const;
  [[nodiscard]] std::vector<index::Neighbor> search(
      const query::Query& query) const;
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;

 private:
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shuffled_to_real_.size();
  }
  [[nodiscard]] std::vector<std::float32_t> centroid_distances(
      const query::Query& query) const;
  [[nodiscard]] std::vector<std::size_t> probe(const query::Query& query) const;

  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::vector<std::uint32_t> shuffled_to_real_;
  std::vector<std::uint32_t> real_to_shuffled_;
};

}  // namespace caracal::server::snapshot
