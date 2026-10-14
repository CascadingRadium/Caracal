#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdfloat>
#include <vector>

namespace caracal::server::index {

class Cluster {
 public:
  Cluster(std::vector<std::float32_t> centroid,
          std::vector<std::uint32_t> members);

  [[nodiscard]] std::size_t dims() const noexcept { return centroid_.size(); }
  [[nodiscard]] std::span<const std::float32_t> centroid() const noexcept {
    return centroid_;
  }
  [[nodiscard]] std::span<const std::uint32_t> members() const noexcept {
    return members_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return members_.size(); }
  [[nodiscard]] bool empty() const noexcept { return members_.empty(); }

 private:
  std::vector<std::float32_t> centroid_;
  std::vector<std::uint32_t> members_;
};

}  // namespace caracal::server::index
