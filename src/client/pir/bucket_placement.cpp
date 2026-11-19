#include "src/client/pir/bucket_placement.hpp"

#include <stdexcept>

namespace caracal::client::pir {

std::vector<std::uint32_t> PlaceLabels(const common::pir::BucketLayout& layout,
                                       std::span<const std::uint32_t> ranked) {
  std::vector<bool> seen(layout.num_lists(), false);
  std::vector<std::uint32_t> placed(layout.num_buckets(), kNoLabel);
  for (const std::uint32_t label : ranked) {
    // INSECURE-POC: a label names its bucket, so same-bucket ranks show.
    const std::size_t bucket = layout.bucket_of(label);
    if (seen[label]) {
      throw std::invalid_argument("PlaceLabels: labels repeat");
    }
    seen[label] = true;
    if (placed[bucket] == kNoLabel) {
      placed[bucket] = label;
    }
  }
  return placed;
}

}  // namespace caracal::client::pir
