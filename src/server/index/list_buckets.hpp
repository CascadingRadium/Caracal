#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "src/common/pir/buckets.hpp"
#include "src/server/index/cluster.hpp"

namespace caracal::server::index {

[[nodiscard]] std::size_t DefaultNprobe(std::size_t num_lists);
[[nodiscard]] std::size_t DefaultNumBuckets(std::size_t num_lists);
[[nodiscard]] std::size_t NumBucketsFor(std::size_t num_lists,
                                        std::size_t nprobe);

class ListBuckets {
 public:
  ListBuckets(std::size_t num_buckets, std::vector<std::uint32_t> bucket_of);

  [[nodiscard]] const common::pir::BucketLayout& layout() const noexcept {
    return layout_;
  }
  [[nodiscard]] std::span<const std::uint32_t> bucket_of() const noexcept {
    return bucket_of_;
  }
  [[nodiscard]] std::span<const std::uint32_t> lists(std::size_t bucket) const;

 private:
  common::pir::BucketLayout layout_;
  std::vector<std::uint32_t> bucket_of_;
  std::vector<std::uint32_t> by_bucket_;
  std::vector<std::size_t> starts_;
};

struct BucketOptions {
  std::optional<std::size_t> num_buckets = std::nullopt;
  std::optional<std::size_t> nprobe = std::nullopt;
};

[[nodiscard]] ListBuckets AssignBuckets(std::span<const Cluster> clusters,
                                        const BucketOptions& options = {});

}  // namespace caracal::server::index
