#include "src/client/pir/bucket_placement.hpp"

#include <exception>
#include <stdexcept>
#include <string>

#include "absl/types/span.h"
#include "psi/utils/cuckoo_index.h"

namespace caracal::client::pir {

std::vector<std::uint32_t> PlaceLabels(const common::pir::BucketLayout& layout,
                                       std::span<const std::uint32_t> labels) {
  if (labels.size() > layout.batch_size()) {
    throw std::invalid_argument(
        "PlaceLabels: more labels than the buckets are made for");
  }
  std::vector<bool> seen(layout.num_labels(), false);
  std::vector<unsigned __int128> codes;
  codes.reserve(labels.size());
  for (const std::uint32_t label : labels) {
    if (label >= layout.num_labels()) {
      throw std::out_of_range("PlaceLabels: label out of range");
    }
    if (seen[label]) {
      throw std::invalid_argument("PlaceLabels: labels repeat");
    }
    seen[label] = true;
    codes.push_back(layout.code(label));
  }

  psi::CuckooIndex index(layout.cuckoo_options());
  try {
    index.Insert(absl::MakeConstSpan(codes));
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("PlaceLabels: cuckoo placement failed: ") + e.what());
  }
  std::vector<std::uint32_t> placed(layout.num_buckets(), kNoLabel);
  const std::vector<psi::CuckooIndex::Bin>& bins = index.bins();
  for (std::size_t b = 0; b < bins.size(); ++b) {
    if (!bins[b].IsEmpty()) {
      placed[b] = labels[bins[b].InputIdx()];
    }
  }
  return placed;
}

}  // namespace caracal::client::pir
