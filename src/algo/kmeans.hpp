#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/index/cluster.hpp"
#include "src/index/corpus.hpp"

namespace caracal::algo {

struct KMeansOptions {
  std::size_t num_clusters = 0;
  std::size_t max_iterations = 25;
  std::uint64_t seed = 42;
};

class KMeans {
 public:
  explicit KMeans(KMeansOptions options);

  [[nodiscard]] const KMeansOptions& options() const noexcept {
    return options_;
  }
  [[nodiscard]] std::vector<index::Cluster> fit(
      const index::Corpus& corpus) const;

 private:
  KMeansOptions options_;
};

}  // namespace caracal::algo
