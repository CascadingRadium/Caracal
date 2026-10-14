#include "src/server/query_service.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/util/parallel.hpp"
#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server {

std::size_t DefaultNprobe(std::size_t num_vectors) {
  const auto root = static_cast<std::size_t>(
      std::lround(std::sqrt(std::sqrt(static_cast<double>(num_vectors)))));
  return std::max<std::size_t>(root, 1);
}

QueryService QueryService::Open(const std::filesystem::path& path,
                                QueryServiceOptions options) {
  if (options.nprobe.has_value() && *options.nprobe == 0) {
    throw std::invalid_argument("QueryService: nprobe must be > 0");
  }
  // The handle constructs (and so memory-maps) the index; this layer never
  // sees it.
  snapshot::IndexHandle handle(path, {.seed = options.shuffle_seed});
  return QueryService(std::move(handle), options.nprobe);
}

QueryService::QueryService(snapshot::IndexHandle handle,
                           std::optional<std::size_t> nprobe)
    : handle_(std::move(handle)) {
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  shape_ = snap.shape();
  nprobe_ = std::min(nprobe.value_or(DefaultNprobe(shape_.num_vectors)),
                     shape_.num_lists);
  try {
    // Real list order, so any snapshot packs the same database.
    const std::vector<std::uint32_t> packed = snap.pack_lists();
    const common::pir::PirParams params{
        .num_elements = shape_.num_lists,
        .element_coeffs = packed.size() / shape_.num_lists};
    pir_db_ = std::make_shared<const PirDatabase>(params, packed);
    pir_params_ = params;
  } catch (const std::invalid_argument&) {
    // The index does not fit the PIR layout: pir_params() throws.
  }
}

common::pir::PirParams QueryService::pir_params() const {
  if (!pir_params_.has_value()) {
    throw std::invalid_argument(
        "QueryService: the index does not fit the PIR layout");
  }
  return *pir_params_;
}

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
    const snapshot::Snapshot& snapshot, const HeServer& he,
    std::span<const seal::Ciphertext> enc_query) const {
  return snapshot.encrypted_centroid_distances(
      he,
      query::ValidateEncryptedQuery(shape_, enc_query, he.params().plain_bits));
}

Answer QueryService::SelectSingle(
    const PirServer& pir, const snapshot::Snapshot& snapshot,
    const common::pir::EncodedSelector& selector) const {
  const common::pir::PirParams expected = pir_params();
  if (pir.params().num_elements != expected.num_elements ||
      pir.params().element_coeffs != expected.element_coeffs) {
    throw std::invalid_argument(
        "QueryService::SelectSingle: PIR server not made with pir_params()");
  }
  return snapshot.pir_select_single(pir, *pir_db_, selector);
}

std::vector<Answer> QueryService::FetchLists(
    const PirServer& pir, const snapshot::Snapshot& snapshot,
    std::span<const common::pir::EncodedSelector> selectors,
    std::size_t parallelism) const {
  std::vector<Answer> answers(selectors.size());
  // Each worker writes only its own slot; PirServer and the snapshot are
  // read-only here.
  common::util::ParallelFor(selectors.size(), parallelism, [&](std::size_t i) {
    answers[i] = SelectSingle(pir, snapshot, selectors[i]);
  });
  return answers;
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

}  // namespace caracal::server
