#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace caracal::common::pir {

// Batch PIR's buckets, built from public values only, so both sides build the
// same layout. Two-choice hashing: one bucket per batch slot, and each label
// listed in the 2 buckets its code hashes to. A batch may not fit; the client
// keeps the nearest labels that do (client/pir/bucket_placement).
class BucketLayout {
 public:
  BucketLayout(std::size_t num_labels, std::size_t batch_size);

  [[nodiscard]] std::size_t num_labels() const noexcept {
    return codes_.size();
  }
  [[nodiscard]] std::size_t batch_size() const noexcept {
    return buckets_.size();
  }
  [[nodiscard]] std::size_t num_buckets() const noexcept {
    return buckets_.size();
  }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::span<const std::uint32_t> bucket(std::size_t b) const;
  [[nodiscard]] std::size_t padding_cell(std::size_t b) const;
  [[nodiscard]] std::size_t cell(std::size_t b, std::uint32_t label) const;
  [[nodiscard]] unsigned __int128 code(std::uint32_t label) const;
  // The distinct buckets that list `label`: one or two.
  [[nodiscard]] std::vector<std::size_t> candidates(std::uint32_t label) const;

 private:
  std::vector<unsigned __int128> codes_;
  std::vector<std::vector<std::uint32_t>> buckets_;
  std::size_t capacity_ = 0;
};

}  // namespace caracal::common::pir
