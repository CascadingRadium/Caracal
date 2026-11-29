#include "src/server/query/service.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/pir/cuckoo_layout.hpp"
#include "src/server/index/list_buckets.hpp"
#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server::query {

using server::he::HeServer;
using server::pir::Answer;
using server::pir::PirServer;

QueryService::QueryService(snapshot::IndexHandle handle,
                           std::optional<std::size_t> nprobe)
    : handle_(std::move(handle)) {
  const snapshot::Snapshot snap = handle_.NewSnapshot();
  shape_ = snap.shape();
  pir_params_ = snap.pir_params();
  const std::optional<index::ListBuckets>& assigned = handle_.buckets();
  if (assigned.has_value()) {
    const common::pir::BucketLayout& layout = assigned->layout();
    layout_ = common::pir::LayoutKind::kColoring;
    nprobe_ =
        std::min(nprobe.value_or(index::DefaultNprobe(shape_.num_lists)),
                 shape_.num_lists);
    bucket_labels_.resize(layout.num_buckets());
    for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
      for (std::size_t c = 0; c < layout.bucket_size(b); ++c) {
        bucket_labels_[b].push_back(layout.label(b, c));
      }
    }
  } else {
    layout_ = common::pir::LayoutKind::kCuckoo;
    nprobe_ =
        std::min(nprobe.value_or(index::DefaultNprobe(shape_.num_lists)),
                 shape_.num_lists);
    const common::pir::CuckooLayout layout(shape_.num_lists, nprobe_);
    bucket_labels_.resize(layout.num_buckets());
    for (std::size_t b = 0; b < layout.num_buckets(); ++b) {
      bucket_labels_[b].assign(layout.bucket(b).begin(),
                               layout.bucket(b).end());
    }
  }
  for (const std::vector<std::uint32_t>& labels : bucket_labels_) {
    capacity_ = std::max(capacity_, labels.size() + 1);
  }
}

QueryService QueryService::Open(const std::filesystem::path& path,
                                QueryServiceOptions options) {
  if (options.nprobe.has_value() && *options.nprobe == 0) {
    throw std::invalid_argument("QueryService: nprobe must be > 0");
  }
  snapshot::IndexHandle handle(path);
  return QueryService(std::move(handle), options.nprobe);
}

common::pir::PirParams QueryService::bucket_pir_params() const {
  return {.num_elements = capacity_,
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
  const common::pir::PirParams expected = bucket_pir_params();
  if (pir.params().num_elements != expected.num_elements ||
      pir.params().element_coeffs != expected.element_coeffs) {
    throw std::invalid_argument(
        "QueryService::FetchLists: PIR server not made with "
        "bucket_pir_params()");
  }
  if (selectors.size() != num_buckets()) {
    throw std::invalid_argument(
        "QueryService::FetchLists: needs one selector per bucket");
  }
  std::vector<Answer> answers(selectors.size());
  std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t b = 0; b < selectors.size(); ++b) {
    try {
      answers[b] =
          snapshot.pir_select_bucket(pir, selectors[b], bucket_labels_[b]);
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
