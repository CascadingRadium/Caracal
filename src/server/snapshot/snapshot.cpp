#include "src/server/snapshot/snapshot.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/server/index/pir_database.hpp"

namespace caracal::server::snapshot {

Snapshot::Snapshot(std::shared_ptr<const index::Index> index,
                   std::shared_ptr<const QuantizedCentroids> quantized,
                   std::vector<std::uint32_t> shuffled_to_real)
    : index_(std::move(index)),
      quantized_(std::move(quantized)),
      shuffled_to_real_(std::move(shuffled_to_real)),
      real_to_shuffled_(shuffled_to_real_.size()) {
  if (index_ == nullptr || quantized_ == nullptr ||
      shuffled_to_real_.size() != index_->num_lists()) {
    throw std::invalid_argument("Snapshot: bad index or permutation size");
  }
  std::vector<bool> seen(shuffled_to_real_.size(), false);
  for (std::size_t s = 0; s < shuffled_to_real_.size(); ++s) {
    const std::uint32_t real = shuffled_to_real_[s];
    if (real >= seen.size() || seen[real]) {
      throw std::invalid_argument("Snapshot: not a permutation");
    }
    seen[real] = true;
    real_to_shuffled_[real] = static_cast<std::uint32_t>(s);
  }
}

std::vector<std::float32_t> Snapshot::centroid_distances(
    const query::Query& query) const {
  const std::vector<std::float32_t> real = index_->centroid_distances(query);
  std::vector<std::float32_t> rows(real.size());
  for (std::size_t r = 0; r < real.size(); ++r) {
    rows[real_to_shuffled_[r]] = real[r];
  }
  return rows;
}

EncryptedCentroidDistances Snapshot::encrypted_centroid_distances(
    const HeServer& he, const query::EncryptedQuery& enc_query) const {
  const std::size_t m = num_lists();
  const std::size_t d = quantized_->dims;
  const std::uint64_t t = he.plain_modulus();

  // Pack the centroids in shuffled order: row s is real list
  // shuffled_to_real_[s]. Plaintext rearrangement, so it costs nothing.
  std::vector<std::uint32_t> rows(m * d);
  for (std::size_t s = 0; s < m; ++s) {
    const std::size_t real = shuffled_to_real_[s];
    std::copy_n(quantized_->values.begin() + real * d, d, rows.begin() + s * d);
  }

  EncryptedCentroidDistances out;
  out.for_client = he.InnerProducts(enc_query.ciphertexts(), rows, d);
  const std::vector<std::uint32_t> ip_shares = he.H2A(out.for_client, m);

  out.labels.resize(m);
  out.server_shares.resize(m);
  for (std::size_t s = 0; s < m; ++s) {
    const std::size_t real = shuffled_to_real_[s];
    // Row s carries shuffled ID s by construction; the label is the reverse
    // mapping of the real list packed there.
    out.labels[s] = real_to_shuffled_[real];
    // Unsigned arithmetic wraps mod 2^64, a multiple of t = 2^bits.
    out.server_shares[s] = static_cast<std::uint32_t>(
        (quantized_->norms[real] - 2 * std::uint64_t{ip_shares[s]}) & (t - 1));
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

Answer Snapshot::pir_select_single(
    const PirServer& pir, const common::pir::EncodedSelector& selector) const {
  const index::PirDatabase* db = index_->pir_database();
  if (db == nullptr || pir.params().num_elements != num_lists() ||
      db->params().num_elements != num_lists()) {
    throw std::invalid_argument(
        "Snapshot::pir_select_single: PIR not made for this index");
  }
  return pir.Respond(pir.DecodeSelector(selector), *db, shuffled_to_real_);
}

Answer Snapshot::pir_select_bucket(
    const PirServer& pir, const common::pir::EncodedSelector& selector,
    std::span<const std::uint32_t> bucket_labels) const {
  const index::PirDatabase* db = index_->pir_database();
  const std::size_t capacity = pir.params().num_elements;
  if (db == nullptr || bucket_labels.size() >= capacity) {
    throw std::invalid_argument(
        "Snapshot::pir_select_bucket: PIR not made for this bucket");
  }
  // The real lists behind the bucket's labels (shuffled -> real, at the index
  // boundary), then the padding cell, then empty cells.
  std::vector<std::uint32_t> cells(capacity, kEmptyCell);
  for (std::size_t c = 0; c < bucket_labels.size(); ++c) {
    cells[c] = static_cast<std::uint32_t>(real_list_id(bucket_labels[c]));
  }
  cells[bucket_labels.size()] = kPaddingCell;
  return pir.Respond(pir.DecodeSelector(selector), *db, cells,
                     index_->pir_padding());
}

std::vector<std::uint32_t> Snapshot::pack_lists() const {
  return index::PackLists(index_->clusters(), index_->corpus());
}

std::size_t Snapshot::real_list_id(std::size_t shuffled_id) const {
  if (shuffled_id >= shuffled_to_real_.size()) {
    throw std::out_of_range("Snapshot: shuffled list ID out of range");
  }
  return shuffled_to_real_[shuffled_id];
}

std::vector<std::size_t> Snapshot::probe(const query::Query& query) const {
  const std::size_t m = num_lists();
  const std::size_t nprobe = query.nprobe();

  // Distances indexed by shuffled ID; the ordering never sees a real ID.
  const std::vector<std::float32_t> dist = centroid_distances(query);

  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + nprobe, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                    });
  order.resize(nprobe);
  return order;
}

std::vector<index::Neighbor> Snapshot::search(const query::Query& query) const {
  std::vector<std::size_t> lists = probe(query);
  for (std::size_t& id : lists) {
    id = shuffled_to_real_[id];  // shuffled -> real, at the index boundary
  }
  return index_->search_lists(query, lists);
}

std::span<const std::float32_t> Snapshot::vector(std::uint32_t id) const {
  return index_->corpus().vector(id);
}

}  // namespace caracal::server::snapshot
