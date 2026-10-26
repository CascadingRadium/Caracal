#include "src/server/snapshot/index_handle.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/quant/quantizer.hpp"

namespace caracal::server::snapshot {

IndexHandle::IndexHandle(const std::filesystem::path& path,
                         IndexHandleOptions options)
    : index_(std::make_shared<const index::Index>(path)) {
  if (index_->num_lists() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("IndexHandle: too many lists for uint32 IDs");
  }
  if (options.seed.has_value()) {
    seeded_ = std::make_unique<common::util::SeededRng>(*options.seed);
  }
  auto quantized = std::make_shared<QuantizedCentroids>();
  quantized->dims = index_->dims();
  quantized->values.reserve(index_->num_lists() * index_->dims());
  for (std::size_t j = 0; j < index_->num_lists(); ++j) {
    const std::vector<std::uint32_t> q =
        index_->quantizer().Quantize(index_->centroid(j));
    quantized->values.insert(quantized->values.end(), q.begin(), q.end());
    quantized->norms.push_back(common::quant::SquaredNorm(q));
  }
  quantized_ = std::move(quantized);
}

Snapshot IndexHandle::NewSnapshot() const {
  std::vector<std::uint32_t> perm(index_->num_lists());
  std::iota(perm.begin(), perm.end(), std::uint32_t{0});

  if (seeded_ != nullptr) {
    std::lock_guard lock(seeded_->mu);
    std::shuffle(perm.begin(), perm.end(), seeded_->rng);
  } else {
    common::util::AesCtrRng rng;
    std::shuffle(perm.begin(), perm.end(), rng);
  }
  return Snapshot(index_, quantized_, std::move(perm));
}

}  // namespace caracal::server::snapshot
