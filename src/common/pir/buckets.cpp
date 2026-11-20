#include "src/common/pir/buckets.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace caracal::common::pir {

std::string_view LayoutName(LayoutKind kind) {
  return kind == LayoutKind::kCuckoo ? "cuckoo" : "coloring";
}

LayoutKind ParseLayout(std::string_view name) {
  if (name == "coloring") {
    return LayoutKind::kColoring;
  }
  if (name == "cuckoo") {
    return LayoutKind::kCuckoo;
  }
  throw std::invalid_argument(
      "layout must be \"coloring\" or \"cuckoo\", not \"" + std::string(name) +
      "\"");
}

BucketLayout::BucketLayout(std::size_t num_lists, std::size_t num_buckets)
    : num_lists_(num_lists), num_buckets_(num_buckets) {
  if (num_buckets_ == 0 || num_buckets_ > num_lists_) {
    throw std::invalid_argument(
        "BucketLayout: needs 0 < num_buckets <= num_lists");
  }
  if (num_lists_ > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("BucketLayout: labels must fit in uint32");
  }
}

std::size_t BucketLayout::bucket_size(std::size_t bucket) const {
  if (bucket >= num_buckets_) {
    throw std::out_of_range("BucketLayout: bucket out of range");
  }
  return (num_lists_ - bucket + num_buckets_ - 1) / num_buckets_;
}

std::uint32_t BucketLayout::label(std::size_t bucket, std::size_t cell) const {
  if (cell >= bucket_size(bucket)) {
    throw std::out_of_range("BucketLayout: cell out of range");
  }
  return static_cast<std::uint32_t>(bucket + cell * num_buckets_);
}

std::size_t BucketLayout::bucket_of(std::uint32_t label) const {
  if (label >= num_lists_) {
    throw std::out_of_range("BucketLayout: label out of range");
  }
  return label % num_buckets_;
}

std::size_t BucketLayout::cell_of(std::uint32_t label) const {
  if (label >= num_lists_) {
    throw std::out_of_range("BucketLayout: label out of range");
  }
  return label / num_buckets_;
}

}  // namespace caracal::common::pir
