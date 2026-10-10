#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/index/cluster.hpp"
#include "src/index/index.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/query/query.hpp"
#include "src/utils/he_server.hpp"

namespace caracal::snapshot {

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

  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shuffled_to_real_.size();
  }
  [[nodiscard]] std::size_t dims() const noexcept { return index_->dims(); }
  [[nodiscard]] query::IndexShape shape() const noexcept {
    return index_->shape();
  }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return index_->num_vectors();
  }
  [[nodiscard]] std::size_t real_list_id(std::size_t shuffled_id) const;
  [[nodiscard]] std::size_t shuffled_list_id(std::size_t real_id) const;
  [[nodiscard]] std::vector<std::float32_t> centroid_distances(
      const query::Query& query) const;
  [[nodiscard]] EncryptedCentroidDistances encrypted_centroid_distances(
      const utils::HeServer& he, const query::EncryptedQuery& enc_query) const;
  [[nodiscard]] pir::Answer pir_select_single(
      const pir::PirServer& pir, const pir::PirDatabase& db,
      const pir::EncodedSelector& selector) const;
  [[nodiscard]] std::span<const std::float32_t> centroid(
      std::size_t shuffled_id) const;
  [[nodiscard]] std::span<const std::uint32_t> list(
      std::size_t shuffled_id) const;
  [[nodiscard]] std::size_t list_size(std::size_t shuffled_id) const;
  [[nodiscard]] std::vector<std::size_t> probe(const query::Query& query) const;
  [[nodiscard]] std::vector<index::Neighbor> search(
      const query::Query& query) const;
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;

 private:
  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::vector<std::uint32_t> shuffled_to_real_;
  std::vector<std::uint32_t> real_to_shuffled_;
};

}  // namespace caracal::snapshot
