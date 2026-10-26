#include "src/server/query/service.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server::query {

using server::he::HeServer;
using server::pir::Answer;
using server::pir::PirServer;

namespace {

std::size_t DefaultNprobe(std::size_t num_lists) {
  const auto root = static_cast<std::size_t>(
      std::lround(std::sqrt(static_cast<double>(num_lists))));
  return std::max<std::size_t>(root, 1);
}

}  // namespace

QueryService::QueryService(snapshot::IndexHandle handle,
                           std::optional<std::size_t> nprobe)
    : handle_(std::move(handle)) {
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  shape_ = snap.shape();
  nprobe_ = std::min(nprobe.value_or(DefaultNprobe(shape_.num_lists)),
                     shape_.num_lists);
  pir_params_ = snap.pir_params();
  if (pir_params_.has_value()) {
    buckets_.emplace(shape_.num_lists, nprobe_);
  }
}

QueryService QueryService::Open(const std::filesystem::path& path,
                                QueryServiceOptions options) {
  if (options.nprobe.has_value() && *options.nprobe == 0) {
    throw std::invalid_argument("QueryService: nprobe must be > 0");
  }
  snapshot::IndexHandle handle(path, {.seed = options.shuffle_seed});
  return QueryService(std::move(handle), options.nprobe);
}

const common::pir::BucketLayout& QueryService::buckets() const {
  if (!buckets_.has_value()) {
    throw std::invalid_argument(
        "QueryService: the index does not fit the PIR layout");
  }
  return *buckets_;
}

common::pir::PirParams QueryService::bucket_pir_params() const {
  return {.num_elements = buckets().capacity(),
          .element_coeffs = pir_params().element_coeffs};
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

std::vector<Answer> QueryService::FetchLists(
    const PirServer& pir, const snapshot::Snapshot& snapshot,
    std::span<const common::pir::EncodedSelector> selectors) const {
  const common::pir::BucketLayout& layout = buckets();
  const common::pir::PirParams expected = bucket_pir_params();
  if (pir.params().num_elements != expected.num_elements ||
      pir.params().element_coeffs != expected.element_coeffs) {
    throw std::invalid_argument(
        "QueryService::FetchLists: PIR server not made with "
        "bucket_pir_params()");
  }
  if (selectors.size() != layout.num_buckets()) {
    throw std::invalid_argument(
        "QueryService::FetchLists: needs one selector per bucket");
  }
  std::vector<Answer> answers(selectors.size());
  std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t b = 0; b < selectors.size(); ++b) {
    try {
      answers[b] =
          snapshot.pir_select_bucket(pir, selectors[b], layout.bucket(b));
    } catch (...) {
#pragma omp critical(caracal_fetch_error)
      if (!error) {
        error = std::current_exception();
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
  return answers;
}

std::vector<std::vector<std::float32_t>> QueryService::GetVectors(
    std::span<const std::uint32_t> ids) const {
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  std::vector<std::vector<std::float32_t>> out;
  out.reserve(ids.size());
  for (const std::uint32_t id : ids) {
    const auto row = snap.vector(id);
    out.emplace_back(row.begin(), row.end());
  }
  return out;
}

}  // namespace caracal::server::query
