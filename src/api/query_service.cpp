// SPDX-License-Identifier: Apache-2.0
#include "src/api/query_service.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "src/snapshot/snapshot.hpp"

namespace caracal::api {

QueryService QueryService::Open(const std::filesystem::path& path,
                                QueryServiceOptions options) {
  if (options.nprobe == 0) {
    throw std::invalid_argument("QueryService: nprobe must be > 0");
  }
  // The factory opens (memory-maps) the index; this layer never sees it.
  snapshot::SnapshotFactory factory = snapshot::SnapshotFactory::Open(
      path, {.seed = options.shuffle_seed});
  const std::size_t nprobe = std::min(options.nprobe, factory.num_lists());
  return QueryService(std::move(factory), nprobe);
}

QueryService::QueryService(snapshot::SnapshotFactory factory,
                           std::size_t nprobe)
    : factory_(std::move(factory)), nprobe_(nprobe) {}

std::vector<data::VectorId> QueryService::Search(
    std::span<const std::float32_t> query, std::size_t k) const {
  // One snapshot per query: a fresh cluster-ID shuffle every time.
  const snapshot::Snapshot snap = factory_.NewSnapshot();
  const std::vector<ivf::Neighbor> neighbors = snap.search(query, nprobe_, k);
  std::vector<data::VectorId> ids;
  ids.reserve(neighbors.size());
  for (const ivf::Neighbor& n : neighbors) {
    ids.push_back(n.id);
  }
  return ids;
}

snapshot::EncryptedCentroidDistances QueryService::CentroidDistanceShares(
    const snapshot::Snapshot& snapshot, const utils::HeServer& he,
    std::span<const seal::Ciphertext> enc_query) const {
  return snapshot.encrypted_centroid_distances(he, enc_query);
}

pir::Answer QueryService::SelectSingle(
    const pir::PirServer& pir, const snapshot::Snapshot& snapshot,
    const pir::EncodedSelector& selector) const {
  const pir::PirParams expected = pir_params();
  if (pir.params().num_elements != expected.num_elements ||
      pir.params().element_coeffs != expected.element_coeffs) {
    throw std::invalid_argument(
        "QueryService::SelectSingle: PIR server not made with pir_params()");
  }
  return snapshot.pir_select_single(pir, factory_.pir_database(), selector);
}

std::vector<std::vector<std::float32_t>> QueryService::GetVectors(
    std::span<const data::VectorId> ids) const {
  const snapshot::Snapshot snap = factory_.NewSnapshot();
  std::vector<std::vector<std::float32_t>> out;
  out.reserve(ids.size());
  for (const data::VectorId id : ids) {
    const auto row = snap.vector(id);  // throws if out of range
    out.emplace_back(row.begin(), row.end());
  }
  return out;
}

}  // namespace caracal::api
