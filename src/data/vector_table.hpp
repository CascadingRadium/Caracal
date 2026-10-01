// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <memory>
#include <span>
#include <stdfloat>
#include <utility>
#include <vector>

#include "src/data/vector_generator.hpp"

namespace caracal::data {

// A dense table of float32 vectors, exposed only through methods. The table is
// `size()` rows of `dims()` values, row-major and contiguous. There is no
// accessor that returns the whole table; callers get one read-only row at a
// time, or a computed result.
//
// The values either live in a heap block the table owns, or in memory it
// borrows (for example a memory-mapped file), kept alive by a shared owner.
//
// The object is move-only (the table can be tens of megabytes).
class VectorTable {
 public:
  // Takes ownership of the table a VectorGenerator generated. Throws
  // std::invalid_argument if `source` has no vectors (already released).
  explicit VectorTable(VectorGenerator&& source);

  // Takes ownership of `values`, which must hold a whole number of rows:
  // values.size() must be a non-zero multiple of dims. Throws
  // std::invalid_argument otherwise, or if dims is zero.
  VectorTable(std::size_t dims, std::vector<std::float32_t> values);

  // Borrows `values` without copying. `owner` must keep that memory alive and
  // unchanged; the table holds it for its whole lifetime. Throws
  // std::invalid_argument on the same shape errors as above, or if `owner` is
  // null.
  VectorTable(std::size_t dims, std::span<const std::float32_t> values,
              std::shared_ptr<const void> owner);

  VectorTable(const VectorTable&) = delete;
  VectorTable& operator=(const VectorTable&) = delete;
  // A moved-from object holds no vectors (size() == 0).
  // Moving a std::vector keeps its heap buffer, so `data_` stays valid.
  VectorTable(VectorTable&& other) noexcept
      : dims_(other.dims_),
        num_vecs_(std::exchange(other.num_vecs_, 0)),
        owned_(std::move(other.owned_)),
        data_(std::exchange(other.data_, {})),
        owner_(std::move(other.owner_)) {}
  VectorTable& operator=(VectorTable&& other) noexcept {
    dims_ = other.dims_;
    num_vecs_ = std::exchange(other.num_vecs_, 0);
    owned_ = std::move(other.owned_);
    data_ = std::exchange(other.data_, {});
    owner_ = std::move(other.owner_);
    return *this;
  }
  ~VectorTable() = default;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }

  // Number of vectors (rows).
  [[nodiscard]] std::size_t size() const noexcept { return num_vecs_; }

  [[nodiscard]] bool empty() const noexcept { return num_vecs_ == 0; }

  // True if the values are borrowed rather than owned.
  [[nodiscard]] bool borrowed() const noexcept { return owner_ != nullptr; }

  // Read-only view of vector `index`. The view stays valid until this object
  // is destroyed or moved from. Throws std::out_of_range if index >= size().
  [[nodiscard]] std::span<const std::float32_t> row(std::size_t index) const;

  // Squared Euclidean distance between vector `index` and `query`. Throws
  // std::out_of_range if index >= size(), and std::invalid_argument if
  // query.size() != dims().
  [[nodiscard]] std::float32_t l2_squared(
      std::size_t index, std::span<const std::float32_t> query) const;

 private:
  std::size_t dims_;
  std::size_t num_vecs_;
  std::vector<std::float32_t> owned_;      // empty when borrowed
  std::span<const std::float32_t> data_;   // into owned_ or borrowed memory
  std::shared_ptr<const void> owner_;      // keeps borrowed memory alive
};

}  // namespace caracal::data
