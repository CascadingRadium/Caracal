// SPDX-License-Identifier: Apache-2.0
#include "src/snapshot/snapshot_factory.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/io/read_io.hpp"
#include "src/utils/quantize.hpp"

namespace caracal::snapshot {

SnapshotFactory SnapshotFactory::Open(const std::filesystem::path& path,
                                      SnapshotFactoryOptions options) {
  // The index shares ownership of the mapping, so the file stays mapped as
  // long as any snapshot still uses the index.
  auto file = std::make_shared<const io::ReadIO>(path, io::ReadMode::kMap);
  const auto bytes = file->bytes();
  return SnapshotFactory(ivf::IvfIndex::FromMapped(bytes, std::move(file)),
                         options);
}

SnapshotFactory::SnapshotFactory(ivf::IvfIndex index,
                                 SnapshotFactoryOptions options)
    : index_(std::make_shared<const ivf::IvfIndex>(std::move(index))) {
  if (index_->num_lists() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("SnapshotFactory: too many lists for uint32 IDs");
  }
  if (options.seed.has_value()) {
    seeded_ = std::make_unique<SeededRng>(*options.seed);
  }

  // Quantize the centroids once; every snapshot shares the result.
  auto quantized = std::make_shared<QuantizedCentroids>();
  quantized->dims = index_->dims();
  quantized->values.reserve(index_->num_lists() * index_->dims());
  for (std::size_t j = 0; j < index_->num_lists(); ++j) {
    const std::vector<std::uint32_t> q = utils::Quantize8(index_->centroid(j));
    quantized->values.insert(quantized->values.end(), q.begin(), q.end());
    quantized->norms.push_back(utils::SquaredNorm(q));
  }
  quantized_ = std::move(quantized);
}

PirLayout SnapshotFactory::pir_layout() const { return MakePirLayout(*index_); }

pir::PirParams SnapshotFactory::pir_params() const {
  return {.num_elements = index_->num_lists(),
          .element_coeffs = pir_layout().element_values()};
}

const pir::PirDatabase& SnapshotFactory::pir_database() const {
  std::call_once(pir_->once, [this] {
    const PirLayout layout = pir_layout();
    pir_->db.emplace(pir_params(), PackLists(*index_, layout));
  });
  return *pir_->db;
}

Snapshot SnapshotFactory::NewSnapshot() const {
  std::vector<std::uint32_t> perm(index_->num_lists());
  std::iota(perm.begin(), perm.end(), std::uint32_t{0});

  if (seeded_ != nullptr) {
    std::lock_guard lock(seeded_->mu);
    std::shuffle(perm.begin(), perm.end(), seeded_->rng);
  } else {
    // A fresh device per call: std::random_device is not guaranteed to be
    // safe for concurrent use.
    std::random_device device;
    std::shuffle(perm.begin(), perm.end(), device);
  }
  return Snapshot(index_, quantized_, std::move(perm));
}

}  // namespace caracal::snapshot
