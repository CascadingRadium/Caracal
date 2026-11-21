#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdfloat>

#include "src/common/io/read_io.hpp"

namespace caracal::server::index {

struct RowLayout {
  std::size_t num_rows = 0;
  std::size_t stride = 0;
  std::size_t offset = 0;
};

class Corpus {
 public:
  Corpus(common::io::ReadIO file, std::size_t dims, RowLayout layout);
  Corpus(Corpus&&) noexcept = default;
  Corpus& operator=(Corpus&&) noexcept = default;
  Corpus(const Corpus&) = delete;
  Corpus& operator=(const Corpus&) = delete;
  ~Corpus() = default;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] std::size_t size() const noexcept { return layout_.num_rows; }
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;

 private:
  common::io::ReadIO file_;
  std::size_t dims_;
  RowLayout layout_;
  const std::float32_t* values_ = nullptr;
};

}  // namespace caracal::server::index
