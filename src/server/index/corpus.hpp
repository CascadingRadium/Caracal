#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/common/io/read_io.hpp"

namespace caracal::server::index {

class Corpus {
 public:
  Corpus(common::io::ReadIO file, std::size_t dims, std::size_t offset = 0,
         std::span<const std::uint32_t> ids = {});
  [[nodiscard]] static Corpus CreateTemp(
      std::size_t dims, std::span<const std::float32_t> values);
  Corpus(Corpus&&) noexcept = default;
  Corpus& operator=(Corpus&&) noexcept = default;
  Corpus(const Corpus&) = delete;
  Corpus& operator=(const Corpus&) = delete;
  ~Corpus() = default;

  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] std::size_t size() const noexcept {
    return values_.size() / dims_;
  }
  [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
  [[nodiscard]] std::span<const std::float32_t> vector(std::uint32_t id) const;
  [[nodiscard]] int fd() const noexcept { return file_.fd(); }
  [[nodiscard]] std::size_t offset() const noexcept { return offset_; }
  [[nodiscard]] std::size_t byte_size() const noexcept {
    return values_.size_bytes();
  }

 private:
  common::io::ReadIO file_;
  std::size_t dims_;
  std::size_t offset_;
  std::span<const std::float32_t> values_;
  std::vector<std::uint32_t> id_to_index_;
};

}  // namespace caracal::server::index
