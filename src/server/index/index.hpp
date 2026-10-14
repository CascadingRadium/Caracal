#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/common/io/read_io.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/pir_database.hpp"
#include "src/server/query/query.hpp"

namespace caracal::server::index {

struct Neighbor {
  std::uint32_t id;
  std::float32_t distance;
};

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
  [[nodiscard]] std::size_t dims() const noexcept { return corpus_.dims(); }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return corpus_.size();
  }
  [[nodiscard]] const Corpus& corpus() const noexcept { return corpus_; }
  [[nodiscard]] std::span<const Cluster> clusters() const noexcept {
    return clusters_;
  }
  // The lists in PIR form, viewing the file's PIR database in place; nullptr
  // if the index has none (its lists do not fit the PIR layout, see
  // PirParamsFor).
  [[nodiscard]] const PirDatabase* pir_database() const noexcept {
    return pir_.has_value() ? &*pir_ : nullptr;
  }
  // The padding list in PIR form: one element, a list of as many points as
  // the others but none real (PackList of an empty list). Batch PIR serves
  // it from every bucket's padding cell. nullptr if there is no PIR
  // database.
  [[nodiscard]] const PirDatabase* pir_padding() const noexcept {
    return pir_padding_.has_value() ? &*pir_padding_ : nullptr;
  }
  [[nodiscard]] query::IndexShape shape() const noexcept {
    return {
        .dims = dims(), .num_vectors = num_vectors(), .num_lists = num_lists()};
  }
  [[nodiscard]] std::span<const std::float32_t> centroid(
      std::size_t list_id) const;
  [[nodiscard]] std::span<const std::uint32_t> list(std::size_t list_id) const;
  [[nodiscard]] std::size_t list_size(std::size_t list_id) const;
  [[nodiscard]] std::vector<std::float32_t> centroid_distances(
      const query::Query& query) const;
  [[nodiscard]] std::vector<std::size_t> probe(const query::Query& query) const;
  [[nodiscard]] std::vector<Neighbor> search(const query::Query& query) const;
  [[nodiscard]] std::vector<Neighbor> search_lists(
      const query::Query& query, std::span<const std::size_t> list_ids) const;

 private:
  const Cluster& at(std::size_t list_id) const;
  std::vector<Cluster> clusters_;
  // Views corpus_'s mapping, which lives as long as the Index (not movable).
  std::optional<PirDatabase> pir_;
  std::optional<PirDatabase> pir_padding_;  // owns its words
  Corpus corpus_;
};

}  // namespace caracal::server::index
