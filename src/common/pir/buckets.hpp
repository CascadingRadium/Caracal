#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "psi/utils/cuckoo_index.h"

// Batch PIR's buckets (Panther step 5: F_BatchPIR in the paper's Fig. 7,
// Angel et al.'s cuckoo batch code, OpenPanther's MultiQuery). Every label
// 0 .. num_labels-1 (the shuffled list IDs a query reveals) is listed in each
// distinct bucket its kBucketHashes public hashes pick. The client places
// each selected label in one of its buckets by cuckoo hashing
// (psi::CuckooIndex) and queries every bucket once, so the server passes over
// each list about kBucketHashes times per query instead of once per label.
//
// Bucket b is a PIR grid of capacity() cells: cell c < bucket(b).size() holds
// label bucket(b)[c], cell padding_cell(b) holds the padding list (a list
// with no points), and the rest are empty. A bucket that got no selected
// label is queried for its padding cell.
//
// The layout follows from public values only (the label count, the batch
// size and a fixed public hash), so both sides build the same one, and it
// reveals nothing about a query or the data.
namespace caracal::common::pir {

inline constexpr std::size_t kBucketHashes = 3;

class BucketLayout {
 public:
  // Buckets for placing up to `batch_size` of `num_labels` labels at once.
  // The bucket count is psi's SelectParams for a 2^-40 cuckoo failure rate.
  // Throws std::invalid_argument unless 0 < batch_size <= num_labels and
  // num_labels fits in uint32.
  BucketLayout(std::size_t num_labels, std::size_t batch_size);

  [[nodiscard]] std::size_t num_labels() const noexcept {
    return codes_.size();
  }
  [[nodiscard]] std::size_t batch_size() const noexcept {
    return options_.num_input;
  }
  [[nodiscard]] std::size_t num_buckets() const noexcept {
    return buckets_.size();
  }
  // Cells per bucket: the largest bucket's labels plus the padding cell.
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

  // Bucket b's labels, ascending. Throws std::out_of_range if b is not a
  // bucket.
  [[nodiscard]] std::span<const std::uint32_t> bucket(std::size_t b) const;
  // The cell of bucket b that holds the padding list.
  [[nodiscard]] std::size_t padding_cell(std::size_t b) const;
  // The cell of `label` in bucket b. Throws std::out_of_range if the bucket
  // does not list it.
  [[nodiscard]] std::size_t cell(std::size_t b, std::uint32_t label) const;
  // The label's public 128-bit hash: psi::CuckooIndex's input code for it.
  [[nodiscard]] unsigned __int128 code(std::uint32_t label) const;
  // psi's cuckoo parameters for placing batch_size() labels.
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
