#include "src/snapshot/snapshot.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/data/distance.hpp"
#include "src/utils/quantize.hpp"

namespace caracal::snapshot {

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

std::size_t Snapshot::shuffled_list_id(std::size_t real_id) const {
  if (real_id >= real_to_shuffled_.size()) {
    throw std::out_of_range("Snapshot: real list ID out of range");
  }
  return real_to_shuffled_[real_id];
}

std::vector<index::CentroidDistance> Snapshot::centroid_distances(
    std::span<const std::float32_t> query) const {
  std::vector<index::CentroidDistance> rows(num_lists());
  for (const index::CentroidDistance& cd : index_->centroid_distances(query)) {
    const std::size_t s = real_to_shuffled_[cd.list_id];
    rows[s] = {s, cd.distance};
  }
  return rows;
}

EncryptedCentroidDistances Snapshot::encrypted_centroid_distances(
    const utils::HeServer& he,
    std::span<const seal::Ciphertext> enc_query) const {
  const std::size_t m = num_lists();
  const std::size_t d = quantized_->dims;
  if (enc_query.size() != d) {
    throw std::invalid_argument(
        "Snapshot: need one query ciphertext per dimension");
  }
  const std::uint64_t t = he.plain_modulus();
  if (utils::MaxQuantizedDistance(d) >= t) {
    throw std::invalid_argument(
        "Snapshot: quantized distances could wrap mod t; raise plain_bits");
  }

  // Pack the centroids in shuffled order: row s is real list
  // shuffled_to_real_[s]. Plaintext rearrangement, so it costs nothing.
  std::vector<std::uint32_t> rows(m * d);
  for (std::size_t s = 0; s < m; ++s) {
    const std::size_t real = shuffled_to_real_[s];
    std::copy_n(quantized_->values.begin() + real * d, d, rows.begin() + s * d);
  }

  EncryptedCentroidDistances out;
  out.for_client = he.InnerProducts(enc_query, rows, d);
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

pir::Answer Snapshot::pir_select_single(
    const pir::PirServer& pir, const pir::PirDatabase& db,
    const pir::EncodedSelector& selector) const {
  if (pir.params().num_elements != num_lists() ||
      db.params().num_elements != num_lists()) {
    throw std::invalid_argument(
        "Snapshot::pir_select_single: PIR not made for this index");
  }
  // Grid cell s holds real list shuffled_to_real_[s], so the cell the client
  // selects is its shuffled label.
  return pir.Respond(pir.DecodeSelector(selector), db, shuffled_to_real_);
}

std::size_t Snapshot::real_list_id(std::size_t shuffled_id) const {
  if (shuffled_id >= shuffled_to_real_.size()) {
    throw std::out_of_range("Snapshot: shuffled list ID out of range");
  }
  return shuffled_to_real_[shuffled_id];
}

std::span<const std::float32_t> Snapshot::centroid(
    std::size_t shuffled_id) const {
  return index_->centroid(real_list_id(shuffled_id));
}

std::span<const data::VectorId> Snapshot::list(std::size_t shuffled_id) const {
  return index_->list(real_list_id(shuffled_id));
}

std::size_t Snapshot::list_size(std::size_t shuffled_id) const {
  return index_->list_size(real_list_id(shuffled_id));
}

std::vector<std::size_t> Snapshot::probe(std::span<const std::float32_t> query,
                                         std::size_t nprobe) const {
  if (query.size() != dims()) {
    throw std::invalid_argument("Snapshot::probe: query size must equal dims");
  }
  const std::size_t m = num_lists();
  if (nprobe == 0 || nprobe > m) {
    throw std::invalid_argument("Snapshot::probe: nprobe out of range");
  }

  // Distances indexed by shuffled ID; the ordering never sees a real ID.
  std::vector<std::float32_t> dist(m);
  for (const index::CentroidDistance& cd : centroid_distances(query)) {
    dist[cd.list_id] = cd.distance;
  }

  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::partial_sort(order.begin(), order.begin() + nprobe, order.end(),
                    [&](std::size_t a, std::size_t b) {
                      return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                    });
  order.resize(nprobe);
  return order;
}

std::vector<index::Neighbor> Snapshot::search(
    std::span<const std::float32_t> query, std::size_t nprobe,
    std::size_t k) const {
  if (k == 0) {
    throw std::invalid_argument("Snapshot::search: k must be > 0");
  }
  std::vector<std::size_t> lists = probe(query, nprobe);
  for (std::size_t& id : lists) {
    id = shuffled_to_real_[id];  // shuffled -> real, at the index boundary
  }
  return index_->search_lists(query, lists, k);
}

std::span<const std::float32_t> Snapshot::vector(data::VectorId id) const {
  return index_->vectors().row(id);
}

}  // namespace caracal::snapshot
