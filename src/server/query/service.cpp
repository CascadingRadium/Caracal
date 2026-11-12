#include "src/server/query/service.hpp"

#include <algorithm>
#include <cmath>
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

// u = 1.23 sqrt(t): batch PIR drops some far lists, and probing 1.23x more
// than sqrt(t) recovers the recall of fetching all sqrt(t) (measured on
// SIFT-1M and Deep1B-1M).
std::size_t DefaultNprobe(std::size_t num_lists) {
  const auto u = static_cast<std::size_t>(
      std::lround(1.23 * std::sqrt(static_cast<double>(num_lists))));
  return std::max<std::size_t>(u, 1);
}

}  // namespace

QueryService::QueryService(snapshot::IndexHandle handle,
                           QueryServiceOptions options)
    : handle_(std::move(handle)) {
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  shape_ = snap.shape();
  nprobe_ = std::min(options.nprobe.value_or(DefaultNprobe(shape_.num_lists)),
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
  snapshot::IndexHandle handle(path);
  return QueryService(std::move(handle), options);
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

}  // namespace caracal::server::query
