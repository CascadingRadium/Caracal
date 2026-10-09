#include "src/api/query_service.hpp"

#include <cstdint>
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
  // The handle constructs (and so memory-maps) the index; this layer never
  // sees it.
  snapshot::IndexHandle handle(path, {.seed = options.shuffle_seed});
  return QueryService(std::move(handle), options.nprobe);
}

query::IndexShape QueryService::ShapeOf(const snapshot::IndexHandle& handle) {
  return handle.NewSnapshot().shape();
}

QueryService::QueryService(snapshot::IndexHandle handle, std::size_t nprobe)
    : handle_(std::move(handle)),
      shape_(ShapeOf(handle_)),
      nprobe_(std::min(nprobe, shape_.num_lists)) {}

std::vector<std::uint32_t> QueryService::Search(
    std::span<const std::float32_t> query, std::size_t k) const {
  const query::Query validated =
      query::ValidateQuery(shape_, query, nprobe_, k);
  // One snapshot per query: a fresh cluster-ID shuffle every time.
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  const std::vector<index::Neighbor> neighbors = snap.search(validated);
  std::vector<std::uint32_t> ids;
  ids.reserve(neighbors.size());
  for (const index::Neighbor& n : neighbors) {
    ids.push_back(n.id);
  }
  return ids;
}

snapshot::EncryptedCentroidDistances QueryService::CentroidDistanceShares(
    const snapshot::Snapshot& snapshot, const utils::HeServer& he,
    std::span<const seal::Ciphertext> enc_query) const {
  return snapshot.encrypted_centroid_distances(
      he, query::ValidateEncryptedQuery(shape_, enc_query,
                                        he.params().plain_bits));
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
  return snapshot.pir_select_single(pir, handle_.pir_database(), selector);
}

std::vector<std::vector<std::float32_t>> QueryService::GetVectors(
    std::span<const std::uint32_t> ids) const {
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  std::vector<std::vector<std::float32_t>> out;
  out.reserve(ids.size());
  for (const std::uint32_t id : ids) {
    const auto row = snap.vector(id);  // throws if out of range
    out.emplace_back(row.begin(), row.end());
  }
  return out;
}

}  // namespace caracal::api
