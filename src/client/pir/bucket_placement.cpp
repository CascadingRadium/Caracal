#include "src/client/pir/bucket_placement.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace caracal::client::pir {

namespace {

constexpr std::size_t kFree = static_cast<std::size_t>(-1);

// Greedy over a transversal matroid: try labels nearest first and keep one if
// a breadth-first augmenting path frees a bucket for it. That keeps as many
// labels as fit, and no farther label ever displaces a nearer one.
std::vector<std::uint32_t> PlaceNearestFirst(
    const common::pir::BucketLayout& layout,
    std::span<const std::uint32_t> labels) {
  const std::size_t buckets = layout.num_buckets();
  std::vector<std::vector<std::size_t>> candidates;
  candidates.reserve(labels.size());
  for (const std::uint32_t label : labels) {
    candidates.push_back(layout.candidates(label));
  }
  std::vector<std::size_t> owner(buckets, kFree);  // index into labels
  std::vector<std::size_t> parent(buckets);
  std::vector<bool> seen(buckets);
  std::vector<std::size_t> queue;
  queue.reserve(buckets);
  for (std::size_t i = 0; i < labels.size(); ++i) {
    std::ranges::fill(seen, false);
    queue.clear();
    for (const std::size_t b : candidates[i]) {
      seen[b] = true;
      parent[b] = kFree;
      queue.push_back(b);
    }
    std::size_t found = kFree;
    for (std::size_t head = 0; head < queue.size(); ++head) {
      const std::size_t b = queue[head];
      if (owner[b] == kFree) {
        found = b;
        break;
      }
      for (const std::size_t next : candidates[owner[b]]) {
        if (!seen[next]) {
          seen[next] = true;
          parent[next] = b;
          queue.push_back(next);
        }
      }
    }
    if (found == kFree) {
      continue;  // dropped
    }
    std::size_t b = found;
    for (; parent[b] != kFree; b = parent[b]) {
      owner[b] = owner[parent[b]];  // each label on the path moves one bucket
    }
    owner[b] = i;
  }
  std::vector<std::uint32_t> placed(buckets, kNoLabel);
  for (std::size_t b = 0; b < buckets; ++b) {
    if (owner[b] != kFree) {
      placed[b] = labels[owner[b]];
    }
  }
  return placed;
}

}  // namespace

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
  return PlaceNearestFirst(layout, labels);
}

}  // namespace caracal::client::pir
