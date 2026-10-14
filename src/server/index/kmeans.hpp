#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/pack_layout.hpp"

namespace caracal::server::index {

[[nodiscard]] constexpr std::size_t DefaultNumLists(std::size_t num_vectors,
                                                    std::size_t dims) {
  const std::size_t m = PointsPerPlaintext(dims);
  return num_vectors > m ? (num_vectors + m - 1) / m : 1;
}

struct KMeansOptions {
  std::optional<std::size_t> num_clusters = std::nullopt;
  std::size_t max_iterations = 25;
  std::size_t branching = 8;
  std::uint64_t seed = 42;
};

class KMeans {
 public:
  explicit KMeans(KMeansOptions options);

  [[nodiscard]] const KMeansOptions& options() const noexcept {
    return options_;
  }
  [[nodiscard]] std::vector<Cluster> fit(const Corpus& corpus) const;

 private:
  KMeansOptions options_;
};

}  // namespace caracal::server::index
