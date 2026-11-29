#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "psi/utils/cuckoo_index.h"

namespace caracal::common::pir {

inline constexpr std::size_t kBucketHashes = 3;

[[nodiscard]] std::size_t CuckooNumBuckets(std::size_t batch_size);

class CuckooLayout {
 public:
  CuckooLayout(std::size_t num_labels, std::size_t batch_size);

  [[nodiscard]] std::size_t num_labels() const noexcept {
    return codes_.size();
  }
  [[nodiscard]] std::size_t batch_size() const noexcept {
    return options_.num_input;
  }
  [[nodiscard]] std::size_t num_buckets() const noexcept {
    return buckets_.size();
  }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::span<const std::uint32_t> bucket(std::size_t b) const;
  [[nodiscard]] std::size_t padding_cell(std::size_t b) const;
  [[nodiscard]] std::size_t cell(std::size_t b, std::uint32_t label) const;
  [[nodiscard]] unsigned __int128 code(std::uint32_t label) const;
  [[nodiscard]] const psi::CuckooIndex::Options& cuckoo_options()
      const noexcept {
    return options_;
  }

 private:
  psi::CuckooIndex::Options options_;
  std::vector<unsigned __int128> codes_;
  std::vector<std::vector<std::uint32_t>> buckets_;
  std::size_t capacity_ = 0;
};

}  // namespace caracal::common::pir
