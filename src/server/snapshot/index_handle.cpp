#include "src/server/snapshot/index_handle.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/quant/quantizer.hpp"
#include "src/server/snapshot/shuffle.hpp"

namespace caracal::server::snapshot {

IndexHandle::IndexHandle(const std::filesystem::path& path)
    : index_(std::make_shared<const index::Index>(path)) {
  if (index_->num_lists() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("IndexHandle: too many lists for uint32 IDs");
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
  common::util::AesCtrRng rng;
  const auto permutation = [&] {
    std::vector<std::uint32_t> order(index_->num_lists());
    std::iota(order.begin(), order.end(), std::uint32_t{0});
    std::shuffle(order.begin(), order.end(), rng);
    return order;
  };
  std::vector<std::uint32_t> shuffled_to_real =
      index_->buckets().has_value()
          ? ShuffleWithinBuckets(*index_->buckets(), rng)
          : permutation();
  std::vector<std::uint32_t> row_labels = permutation();
  return Snapshot(index_, quantized_, std::move(shuffled_to_real),
                  std::move(row_labels));
}

}  // namespace caracal::server::snapshot
