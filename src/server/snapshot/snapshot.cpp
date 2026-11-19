#include "src/server/snapshot/snapshot.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace caracal::server::snapshot {

using server::he::HeServer;
using server::pir::Answer;
using server::pir::kEmptyCell;
using server::pir::kPaddingCell;
using server::pir::PirServer;

namespace {

bool IsPermutation(std::span<const std::uint32_t> values) {
  std::vector<bool> seen(values.size(), false);
  for (const std::uint32_t v : values) {
    if (v >= seen.size() || seen[v]) {
      return false;
    }
    seen[v] = true;
  }
  return true;
}

}  // namespace

Snapshot::Snapshot(std::shared_ptr<const index::Index> index,
                   std::shared_ptr<const QuantizedCentroids> quantized,
                   std::vector<std::uint32_t> shuffled_to_real,
                   std::vector<std::uint32_t> row_labels)
    : index_(std::move(index)),
      quantized_(std::move(quantized)),
      shuffled_to_real_(std::move(shuffled_to_real)),
      row_labels_(std::move(row_labels)) {
  if (index_ == nullptr || quantized_ == nullptr ||
      shuffled_to_real_.size() != index_->num_lists() ||
      row_labels_.size() != index_->num_lists()) {
    throw std::invalid_argument("Snapshot: bad index or permutation size");
  }
  if (!IsPermutation(shuffled_to_real_) || !IsPermutation(row_labels_)) {
    throw std::invalid_argument("Snapshot: not a permutation");
  }
}

EncryptedCentroidDistances Snapshot::encrypted_centroid_distances(
    const HeServer& he, const query::EncryptedQuery& enc_query) const {
  const std::size_t m = num_lists();
  const std::size_t d = quantized_->dims;
  const std::uint64_t t = he.plain_modulus();

  std::vector<std::uint32_t> rows(m * d);
  for (std::size_t row = 0; row < m; ++row) {
    const std::size_t real = shuffled_to_real_[row_labels_[row]];
    std::copy_n(quantized_->values.begin() + real * d, d,
                rows.begin() + row * d);
  }

  EncryptedCentroidDistances out;
  out.for_client = he.InnerProducts(enc_query.ciphertexts(), rows, d);
  const std::vector<std::uint32_t> ip_shares = he.H2A(out.for_client, m);

  out.labels = row_labels_;
  out.server_shares.resize(m);
  for (std::size_t row = 0; row < m; ++row) {
    const std::size_t real = shuffled_to_real_[row_labels_[row]];
    out.server_shares[row] = static_cast<std::uint32_t>(
        (quantized_->norms[real] - 2 * std::uint64_t{ip_shares[row]}) &
        (t - 1));
  }
  return out;
}

std::optional<common::pir::PirParams> Snapshot::pir_params() const {
  const index::PirDatabase* db = index_->pir_database();
  if (db == nullptr) {
    return std::nullopt;
  }
  return db->params();
}

Answer Snapshot::pir_select_bucket(const PirServer& pir,
                                   const common::pir::EncodedSelector& selector,
                                   std::size_t bucket) const {
  const index::PirDatabase* db = index_->pir_database();
  const common::pir::BucketLayout& layout = index_->buckets().layout();
  const std::size_t capacity = pir.params().num_elements;
  if (db == nullptr || capacity != layout.capacity()) {
    throw std::invalid_argument(
        "Snapshot::pir_select_bucket: PIR not made for this bucket layout");
  }
  const std::size_t size = layout.bucket_size(bucket);
  std::vector<std::uint32_t> cells(capacity, kEmptyCell);
  for (std::size_t c = 0; c < size; ++c) {
    cells[c] =
        static_cast<std::uint32_t>(real_list_id(layout.label(bucket, c)));
  }
  cells[layout.padding_cell(bucket)] = kPaddingCell;
  return pir.Respond(pir.DecodeSelector(selector), *db, cells,
                     index_->pir_padding());
}

std::size_t Snapshot::real_list_id(std::size_t shuffled_id) const {
  if (shuffled_id >= shuffled_to_real_.size()) {
    throw std::out_of_range("Snapshot: shuffled list ID out of range");
  }
  return shuffled_to_real_[shuffled_id];
}

}  // namespace caracal::server::snapshot
