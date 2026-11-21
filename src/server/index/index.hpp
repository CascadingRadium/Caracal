#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/common/io/read_io.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/list_buckets.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/query/query.hpp"

namespace caracal::server::index {

class Index {
 public:
  explicit Index(const std::filesystem::path& path);
  Index(const Index&) = delete;
  Index& operator=(const Index&) = delete;
  Index(Index&&) = delete;
  Index& operator=(Index&&) = delete;
  ~Index() = default;

  [[nodiscard]] std::size_t num_lists() const noexcept {
    return clusters_.size();
  }
  [[nodiscard]] std::size_t dims() const noexcept { return dims_; }
  [[nodiscard]] const common::quant::Quantizer& quantizer() const noexcept {
    return *quantizer_;
  }
  [[nodiscard]] const std::optional<ListBuckets>& buckets() const noexcept {
    return buckets_;
  }
  [[nodiscard]] const PirDatabase* pir_database() const noexcept {
    return pir_.has_value() ? &*pir_ : nullptr;
  }
  [[nodiscard]] const PirDatabase* pir_padding() const noexcept {
    return pir_padding_.has_value() ? &*pir_padding_ : nullptr;
  }
  [[nodiscard]] query::IndexShape shape() const noexcept {
    return {.dims = dims(),
            .num_vectors = num_vectors_,
            .num_lists = num_lists()};
  }
  [[nodiscard]] std::span<const std::float32_t> centroid(
      std::size_t list_id) const;

 private:
  const Cluster& at(std::size_t list_id) const;
  std::unique_ptr<const common::quant::Quantizer> quantizer_;
  common::io::ReadIO file_;  // pir_ views its words in place
  std::vector<Cluster> clusters_;
  std::optional<ListBuckets> buckets_;
  std::size_t dims_ = 0;
  std::size_t num_vectors_ = 0;
  std::optional<PirDatabase> pir_;
  std::optional<PirDatabase> pir_padding_;
};

}  // namespace caracal::server::index
