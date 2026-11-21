#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdfloat>

#include "src/common/io/read_io.hpp"

namespace caracal::server::index {

class Corpus {
 public:
  Corpus(common::io::ReadIO file, std::size_t dims);
  Corpus(Corpus&&) noexcept = default;
  Corpus& operator=(Corpus&&) noexcept = default;
  Corpus(const Corpus&) = delete;
  Corpus& operator=(const Corpus&) = delete;
  ~Corpus() = default;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] std::size_t size() const noexcept {
    return values_.size() / dims_;
  }
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;

 private:
  common::io::ReadIO file_;
  std::size_t dims_;
  std::span<const std::float32_t> values_;
};

}  // namespace caracal::server::index
