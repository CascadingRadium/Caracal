#include "src/server/snapshot/snapshot.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/common/pir/pack_layout.hpp"
#include "src/common/util/distance.hpp"
#include "src/common/util/quantize.hpp"

namespace caracal::server::snapshot {

namespace {

using common::pir::kIdBytes;
using common::pir::kNormBytes;
using common::pir::kNormLimit;
using common::pir::kPaddingId;

void PutBytes(std::uint64_t value, std::size_t bytes, std::uint32_t* out) {
  for (std::size_t b = 0; b < bytes; ++b) {
    out[b] = common::pir::PadValue(
        static_cast<std::uint32_t>((value >> (8 * (bytes - 1 - b))) & 0xFF));
  }
}

}  // namespace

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

Answer Snapshot::pir_select_single(
    const PirServer& pir, const PirDatabase& db,
    const common::pir::EncodedSelector& selector) const {
  if (pir.params().num_elements != num_lists() ||
      db.params().num_elements != num_lists()) {
    throw std::invalid_argument(
        "Snapshot::pir_select_single: PIR not made for this index");
  }
  return pir.Respond(pir.DecodeSelector(selector), db, shuffled_to_real_);
}

std::vector<std::uint32_t> Snapshot::pack_lists() const {
  const std::size_t d = index_->dims();
  if (index_->num_vectors() >= kPaddingId) {
    throw std::invalid_argument(
        "Snapshot::pack_lists: vector IDs do not fit in 3 bytes");
  }
  if (common::util::MaxQuantizedDistance(d) >= kNormLimit) {
    throw std::invalid_argument(
        "Snapshot::pack_lists: squared norms do not fit in 3 bytes");
  }
  std::size_t points = 0;
  for (std::size_t l = 0; l < num_lists(); ++l) {
    points = std::max(points, index_->list_size(l));
  }
  const std::size_t point_values = common::pir::PackedPointValues(d);

  std::vector<std::uint32_t> out(num_lists() * points * point_values);
  std::uint32_t* point = out.data();
  for (std::size_t l = 0; l < num_lists(); ++l) {
    const auto members = index_->list(l);
    for (std::size_t i = 0; i < points; ++i, point += point_values) {
      if (i < members.size()) {
        const std::vector<std::uint32_t> q =
            common::util::Quantize8(index_->corpus().vector(members[i]));
        std::ranges::transform(q, point, common::pir::PadValue);
        PutBytes(members[i], kIdBytes, point + d);
        PutBytes(common::util::SquaredNorm(q), kNormBytes,
                 point + d + kIdBytes);
      } else {
        std::fill_n(point, d, common::pir::PadValue(0));
        PutBytes(kPaddingId, kIdBytes, point + d);
        PutBytes(common::util::MaxQuantizedDistance(d), kNormBytes,
                 point + d + kIdBytes);
      }
    }
  }
  return out;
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
