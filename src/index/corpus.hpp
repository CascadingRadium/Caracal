#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

namespace caracal::index {

class Corpus {
 public:
  Corpus(std::size_t dims, std::span<const std::float32_t> values);
  Corpus(std::size_t dims, std::vector<std::float32_t>&& values) = delete;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] std::size_t size() const noexcept {
    return dims_ == 0 ? 0 : values_.size() / dims_;
  }
  [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;

 private:
  std::size_t dims_;
  std::span<const std::float32_t> values_;
};

}  // namespace caracal::index
