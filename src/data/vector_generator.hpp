// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <stdfloat>
#include <utility>
#include <vector>

namespace caracal::data {

// Generates a dense table of random float32 vectors for testing and for the
// proof of concept: `num_vecs` rows of `dims` values each, uniform in [0, 1).
//
// The table is `num_vecs * dims` floats stored row-major in one heap block
// (about 51 MB for 100,000 x 128), so it never lives on the stack. The output
// is deterministic for a given (dims, num_vecs, seed).
//
// This class only generates. The table is not readable from here; hand it to
// a VectorTable with release() to use it.
class VectorGenerator {
 public:
  static constexpr std::uint64_t kDefaultSeed = 42;

  // Throws std::invalid_argument if dims or num_vecs is zero, and
  // std::length_error if dims * num_vecs overflows std::size_t.
  VectorGenerator(std::size_t dims, std::size_t num_vecs,
                  std::uint64_t seed = kDefaultSeed);

  // A table can be tens of megabytes, so copying is deleted. Move it instead.
  VectorGenerator(const VectorGenerator&) = delete;
  VectorGenerator& operator=(const VectorGenerator&) = delete;
  // A moved-from object holds no vectors (num_vecs() == 0).
  VectorGenerator(VectorGenerator&& other) noexcept
      : dims_(other.dims_),
        num_vecs_(std::exchange(other.num_vecs_, 0)),
        table_(std::move(other.table_)) {}
  VectorGenerator& operator=(VectorGenerator&& other) noexcept {
    dims_ = other.dims_;
    num_vecs_ = std::exchange(other.num_vecs_, 0);
    table_ = std::move(other.table_);
    return *this;
  }
  ~VectorGenerator() = default;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] std::size_t num_vecs() const noexcept { return num_vecs_; }

  // Moves the row-major table (num_vecs() * dims() values) out to the caller.
  // Callable only on an rvalue, e.g. `std::move(data).release()`. Afterwards
  // this object holds no vectors (num_vecs() == 0).
  [[nodiscard]] std::vector<std::float32_t> release() &&;

 private:
  std::size_t dims_;
  std::size_t num_vecs_;
  std::vector<std::float32_t> table_;
};

}  // namespace caracal::data
