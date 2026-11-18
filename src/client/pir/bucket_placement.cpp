#include "src/client/pir/bucket_placement.hpp"

#include <stdexcept>

namespace caracal::client::pir {

std::vector<std::uint32_t> PlaceLabels(const common::pir::BucketLayout& layout,
                                       std::span<const std::uint32_t> labels) {
  if (labels.size() > layout.batch_size()) {
    throw std::invalid_argument(
        "PlaceLabels: more labels than the buckets are made for");
  }
  std::vector<bool> seen(layout.num_labels(), false);
  for (const std::uint32_t label : labels) {
    if (label >= layout.num_labels()) {
      throw std::out_of_range("PlaceLabels: label out of range");
    }
    if (seen[label]) {
      throw std::invalid_argument("PlaceLabels: labels repeat");
    }
    seen[label] = true;
  }
  std::vector<std::uint32_t> placed(layout.num_buckets(), kNoLabel);
  for (const std::uint32_t label : labels) {
    std::uint32_t& slot = placed[layout.bucket_of(label)];
    if (slot == kNoLabel) {
      slot = label;  // labels come nearest first, so the nearest one wins
    }
  }
  return placed;
}

}  // namespace caracal::client::pir
