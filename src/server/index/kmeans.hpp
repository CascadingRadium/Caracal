#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"

namespace caracal::server::index {

// The default list count for num_vectors vectors of `dims` dimensions:
// ceil(num_vectors / m), at least 1, with m = PointsPerPlaintext(dims), so
// every list (at most m points after balancing) fills one PIR plaintext.
// SIFT-1M: m = 30, 33,334 lists.
[[nodiscard]] std::size_t DefaultNumLists(std::size_t num_vectors,
                                          std::size_t dims);

struct KMeansOptions {
  // Lists to build; unset means DefaultNumLists(corpus size, dims).
  std::optional<std::size_t> num_clusters = std::nullopt;
  // Lloyd iterations per split (fewer once the assignment stops changing).
  std::size_t max_iterations = 25;
  // Children per split of the hierarchy (SPANN's small constant k).
  std::size_t branching = 8;
  std::uint64_t seed = 42;
};

// Balanced k-means: SPANN's hierarchical balanced clustering (Chen et al.,
// NeurIPS 2021, §3.2.1), with an exact size at every split in place of
// SPANN's balance penalty. With n points and t lists, every list gets
// exactly floor(n / t) or ceil(n / t) points, so padding each list to the
// largest one (Snapshot::pack_lists) wastes at most one slot per list.
//
// The t list sizes are fixed up front (the first n % t lists get one more
// point). Starting from the whole corpus, a node that owns L lists splits its
// points into min(branching, L) children, each owning a contiguous range of
// those lists and so an exact size. The split is k-means (k-means++ seeds)
// whose assignment step is capacity-constrained: points closest to some
// center choose first and take their nearest center that still has room. A
// node that owns one list becomes that list. Cost is about
// O(n * d * branching * max_iterations * log_branching(t)).
//
// A point near a split boundary can land in a child whose center is not its
// nearest; that is the price of the balance (recall at a fixed nprobe can
// drop against unconstrained k-means).
class KMeans {
 public:
  // Throws std::invalid_argument if num_clusters is set to 0, or
  // max_iterations or branching is 0 (branching must be >= 2).
  explicit KMeans(KMeansOptions options);

  [[nodiscard]] const KMeansOptions& options() const noexcept {
    return options_;
  }

  // Returns the t lists, each with its members in ascending ID order and its
  // centroid the mean of its members. Throws std::invalid_argument if t
  // exceeds the corpus size, std::length_error if the corpus has more than
  // 2^32 - 1 vectors.
  [[nodiscard]] std::vector<Cluster> fit(const Corpus& corpus) const;

 private:
  KMeansOptions options_;
};

}  // namespace caracal::server::index
