#include "src/snapshot/snapshot.hpp"

#include <cstdint>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/utils/distance.hpp"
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
    const utils::HeServer& he,
    const query::EncryptedQuery& enc_query) const {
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

std::span<const std::uint32_t> Snapshot::list(std::size_t shuffled_id) const {
  return index_->list(real_list_id(shuffled_id));
}

std::size_t Snapshot::list_size(std::size_t shuffled_id) const {
  return index_->list_size(real_list_id(shuffled_id));
}

std::vector<std::size_t> Snapshot::probe(
    const query::Query& query) const {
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

std::vector<index::Neighbor> Snapshot::search(
    const query::Query& query) const {
  std::vector<std::size_t> lists = probe(query);
  for (std::size_t& id : lists) {
    id = shuffled_to_real_[id];  // shuffled -> real, at the index boundary
  }
  return index_->search_lists(query, lists);
}

std::span<const std::float32_t> Snapshot::vector(std::uint32_t id) const {
  return index_->corpus().vector(id);
}

}  // namespace caracal::snapshot
