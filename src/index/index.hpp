#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/index/cluster.hpp"
#include "src/index/corpus.hpp"
#include "src/io/read_io.hpp"
#include "src/query/validate_query.hpp"

namespace caracal::index {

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
  [[nodiscard]] query::IndexShape shape() const noexcept {
    return {.dims = dims(),
            .num_vectors = num_vectors(),
            .num_lists = num_lists()};
  }
  [[nodiscard]] std::span<const std::float32_t> centroid(
      std::size_t list_id) const;
  [[nodiscard]] std::span<const std::uint32_t> list(std::size_t list_id) const;
  [[nodiscard]] std::size_t list_size(std::size_t list_id) const;
  // Squared L2 distance from `query` to every centroid: out[j] is the
  // distance to list j.
  // The query methods take a Query (see src/query/validate_query.hpp)
  // made against shape(); they do not check it again.
  [[nodiscard]] std::vector<std::float32_t> centroid_distances(
      const query::Query& query) const;
  [[nodiscard]] std::vector<std::size_t> probe(
      const query::Query& query) const;
  [[nodiscard]] std::vector<Neighbor> search(
      const query::Query& query) const;
  // Scans only `list_ids` (real IDs) and keeps query.k() neighbors;
  // query.nprobe() is not used.
  [[nodiscard]] std::vector<Neighbor> search_lists(
      const query::Query& query,
      std::span<const std::size_t> list_ids) const;

 private:
  const Cluster& at(std::size_t list_id) const;
  io::ReadIO file_;
  Corpus corpus_;
  std::vector<Cluster> clusters_;
};

}  // namespace caracal::index
