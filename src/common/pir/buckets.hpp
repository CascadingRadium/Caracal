#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace caracal::common::pir {

enum class LayoutKind : std::uint8_t { kColoring, kCuckoo };

[[nodiscard]] std::string_view LayoutName(LayoutKind kind);
[[nodiscard]] LayoutKind ParseLayout(std::string_view name);

class BucketLayout {
 public:
  BucketLayout(std::size_t num_lists, std::size_t num_buckets);

  [[nodiscard]] std::size_t num_lists() const noexcept { return num_lists_; }
  [[nodiscard]] std::size_t num_buckets() const noexcept {
    return num_buckets_;
  }
  [[nodiscard]] std::size_t capacity() const noexcept {
    return bucket_size(0) + 1;
  }
  [[nodiscard]] std::size_t bucket_size(std::size_t bucket) const;
  [[nodiscard]] std::size_t padding_cell(std::size_t bucket) const {
    return bucket_size(bucket);
  }
  [[nodiscard]] std::uint32_t label(std::size_t bucket, std::size_t cell) const;
  [[nodiscard]] std::size_t bucket_of(std::uint32_t label) const;
  [[nodiscard]] std::size_t cell_of(std::uint32_t label) const;

 private:
  std::size_t num_lists_;
  std::size_t num_buckets_;
};

}  // namespace caracal::common::pir
