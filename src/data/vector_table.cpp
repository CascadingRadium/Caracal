// SPDX-License-Identifier: Apache-2.0
#include "src/data/vector_table.hpp"

#include <stdexcept>
#include <utility>

#include "src/data/distance.hpp"

namespace caracal::data {

namespace {

// Validates that `values` is a non-empty, whole number of rows of width `dims`.
void CheckShape(std::size_t dims, std::size_t num_values) {
  if (dims == 0) {
    throw std::invalid_argument("VectorTable: dims must be > 0");
  }
  if (num_values == 0 || num_values % dims != 0) {
    throw std::invalid_argument(
        "VectorTable: values must be a non-zero multiple of dims");
  }
}

}  // namespace

VectorTable::VectorTable(VectorGenerator&& source)
    : dims_(source.dims()), num_vecs_(source.num_vecs()) {
  if (num_vecs_ == 0) {
    throw std::invalid_argument("VectorTable: source has no vectors");
  }
  owned_ = std::move(source).release();
  data_ = owned_;
}

VectorTable::VectorTable(std::size_t dims, std::vector<std::float32_t> values)
    : dims_(dims), num_vecs_(0), owned_(std::move(values)) {
  CheckShape(dims_, owned_.size());
  num_vecs_ = owned_.size() / dims_;
  data_ = owned_;
}

VectorTable::VectorTable(std::size_t dims,
                         std::span<const std::float32_t> values,
                         std::shared_ptr<const void> owner)
    : dims_(dims), num_vecs_(0), data_(values), owner_(std::move(owner)) {
  if (owner_ == nullptr) {
    throw std::invalid_argument("VectorTable: borrowed memory needs an owner");
  }
  CheckShape(dims_, data_.size());
  num_vecs_ = data_.size() / dims_;
}

std::span<const std::float32_t> VectorTable::row(std::size_t index) const {
  if (index >= num_vecs_) {
    throw std::out_of_range("VectorTable::row: index out of range");
  }
  return data_.subspan(index * dims_, dims_);
}

std::float32_t VectorTable::l2_squared(
    std::size_t index, std::span<const std::float32_t> query) const {
  if (query.size() != dims_) {
    throw std::invalid_argument(
        "VectorTable::l2_squared: query size must equal dims");
  }
  return L2Squared(row(index), query);
}

}  // namespace caracal::data
