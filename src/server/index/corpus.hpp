#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdfloat>
#include <vector>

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
  Corpus(std::vector<common::io::ReadIO> files, std::size_t dims,
         std::vector<const std::float32_t*> rows);
  Corpus(Corpus&&) noexcept = default;
  Corpus& operator=(Corpus&&) noexcept = default;
  Corpus(const Corpus&) = delete;
  Corpus& operator=(const Corpus&) = delete;
  ~Corpus() = default;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] std::size_t size() const noexcept { return num_ids_; }
  [[nodiscard]] std::span<const std::uint32_t> live_ids() const noexcept {
    return live_;
  }
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;

 private:
  std::vector<common::io::ReadIO> files_;
  std::size_t dims_;
  std::size_t num_ids_ = 0;
  RowLayout layout_;
  const std::float32_t* values_ = nullptr;
  std::vector<const std::float32_t*> rows_;
  std::vector<std::uint32_t> live_;
};

}  // namespace caracal::server::index
