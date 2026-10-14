#include "src/server/index/kmeans.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <utility>

#include "src/common/pir/pack_layout.hpp"
#include "src/common/util/distance.hpp"

namespace caracal::server::index {

std::size_t DefaultNumLists(std::size_t num_vectors, std::size_t dims) {
  const std::size_t m = common::pir::PointsPerPlaintext(dims);
  return num_vectors > m ? (num_vectors + m - 1) / m : 1;
}

namespace {

using common::util::L2Squared;

using Span = std::span<const std::float32_t>;

constexpr std::size_t kUnassigned = std::numeric_limits<std::size_t>::max();
// Below this many points a split's loops run on one thread.
constexpr std::size_t kParallelMin = 4096;

// k-means++ over the points `ids`: k positions into ids.
std::vector<std::size_t> SeedPlusPlus(const Corpus& corpus,
                                      std::span<const std::uint32_t> ids,
                                      std::size_t k, std::mt19937_64& rng) {
  const std::size_t s = ids.size();
  std::uniform_int_distribution<std::size_t> pick(0, s - 1);
  std::uniform_real_distribution<double> unit(0.0, 1.0);

  std::vector<std::size_t> seeds;
  seeds.reserve(k);
  seeds.push_back(pick(rng));

  std::vector<double> min_dist(s);
  const Span first = corpus.vector(ids[seeds.front()]);
#pragma omp parallel for if (s >= kParallelMin)
  for (std::size_t i = 0; i < s; ++i) {
    min_dist[i] = L2Squared(corpus.vector(ids[i]), first);
  }

  while (seeds.size() < k) {
    const double total = std::accumulate(min_dist.begin(), min_dist.end(), 0.0);
    std::size_t next = s - 1;
    if (total <= 0.0) {
      next = pick(rng);
    } else {
      const double target = unit(rng) * total;
      double running = 0.0;
      for (std::size_t i = 0; i < s; ++i) {
        running += min_dist[i];
        if (running > target) {
          next = i;
          break;
        }
      }
    }
    seeds.push_back(next);

    const Span seed = corpus.vector(ids[next]);
#pragma omp parallel for if (s >= kParallelMin)
    for (std::size_t i = 0; i < s; ++i) {
      min_dist[i] =
          std::min(min_dist[i],
                   static_cast<double>(L2Squared(corpus.vector(ids[i]), seed)));
    }
  }
  return seeds;
}

// Splits `ids` into sizes.size() children with exactly sizes[c] points each
// (the sizes sum to ids.size(), each >= 1): k-means whose assignment step
// lets the points closest to some center choose first, each taking its
// nearest center that still has room.
std::vector<std::vector<std::uint32_t>> SplitBalanced(
    const Corpus& corpus, std::span<const std::uint32_t> ids,
    std::span<const std::size_t> sizes, std::size_t iterations,
    std::mt19937_64& rng) {
  const std::size_t s = ids.size();
  const std::size_t k = sizes.size();
  const std::size_t d = corpus.dims();

  std::vector<std::float32_t> centers(k * d);
  const std::vector<std::size_t> seeds = SeedPlusPlus(corpus, ids, k, rng);
  for (std::size_t c = 0; c < k; ++c) {
    const Span row = corpus.vector(ids[seeds[c]]);
    std::copy(row.begin(), row.end(), centers.begin() + c * d);
  }

  std::vector<std::size_t> assign(s, kUnassigned);
  std::vector<std::float32_t> dist(s * k);
  std::vector<std::float32_t> best(s);
  std::vector<std::size_t> order(s);
  std::vector<std::size_t> by_dist(k);
  std::vector<std::size_t> load(k);
  std::vector<double> sums(k * d);
  for (std::size_t iter = 0; iter < iterations; ++iter) {
#pragma omp parallel for if (s >= kParallelMin)
    for (std::size_t i = 0; i < s; ++i) {
      const Span p = corpus.vector(ids[i]);
      std::float32_t* row = dist.data() + i * k;
      for (std::size_t c = 0; c < k; ++c) {
        row[c] = L2Squared(p, Span(centers.data() + c * d, d));
      }
      best[i] = *std::min_element(row, row + k);
    }

    // Most confident points (closest to their best center) choose first.
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
      return best[a] != best[b] ? best[a] < best[b] : a < b;
    });
    std::ranges::fill(load, 0);
    bool changed = false;
    for (const std::size_t i : order) {
      const std::float32_t* row = dist.data() + i * k;
      std::iota(by_dist.begin(), by_dist.end(), std::size_t{0});
      std::ranges::sort(by_dist, [&](std::size_t a, std::size_t b) {
        return row[a] != row[b] ? row[a] < row[b] : a < b;
      });
      for (const std::size_t c : by_dist) {
        if (load[c] < sizes[c]) {
          changed |= assign[i] != c;
          assign[i] = c;
          ++load[c];
          break;
        }
      }
    }
    if (!changed) {
      break;  // the centers would not move
    }

    // Centers move to their members' mean; every child is non-empty.
    std::ranges::fill(sums, 0.0);
    for (std::size_t i = 0; i < s; ++i) {
      const Span p = corpus.vector(ids[i]);
      double* sum = sums.data() + assign[i] * d;
      for (std::size_t j = 0; j < d; ++j) {
        sum[j] += static_cast<double>(p[j]);
      }
    }
    for (std::size_t c = 0; c < k; ++c) {
      const double inv = 1.0 / static_cast<double>(sizes[c]);
      for (std::size_t j = 0; j < d; ++j) {
        centers[c * d + j] = static_cast<std::float32_t>(sums[c * d + j] * inv);
      }
    }
  }

  std::vector<std::vector<std::uint32_t>> children(k);
  for (std::size_t c = 0; c < k; ++c) {
    children[c].reserve(sizes[c]);
  }
  for (std::size_t i = 0; i < s; ++i) {
    children[assign[i]].push_back(ids[i]);
  }
  return children;
}

Cluster MakeCluster(std::vector<std::uint32_t> members, const Corpus& corpus) {
  std::ranges::sort(members);
  const std::size_t d = corpus.dims();
  std::vector<double> sum(d, 0.0);
  for (const std::uint32_t id : members) {
    const Span p = corpus.vector(id);
    for (std::size_t j = 0; j < d; ++j) {
      sum[j] += static_cast<double>(p[j]);
    }
  }
  std::vector<std::float32_t> centroid(d);
  const double inv = 1.0 / static_cast<double>(members.size());
  for (std::size_t j = 0; j < d; ++j) {
    centroid[j] = static_cast<std::float32_t>(sum[j] * inv);
  }
  return Cluster(std::move(centroid), std::move(members));
}

}  // namespace

KMeans::KMeans(KMeansOptions options) : options_(options) {
  if (options_.num_clusters.has_value() && *options_.num_clusters == 0) {
    throw std::invalid_argument("KMeans: num_clusters must be > 0");
  }
  if (options_.max_iterations == 0) {
    throw std::invalid_argument("KMeans: max_iterations must be > 0");
  }
  if (options_.branching < 2) {
    throw std::invalid_argument("KMeans: branching must be >= 2");
  }
}

std::vector<Cluster> KMeans::fit(const Corpus& corpus) const {
  (void)common::pir::PointsPerPlaintext(corpus.dims());
  const std::size_t n = corpus.size();
  const std::size_t t =
      options_.num_clusters.value_or(DefaultNumLists(n, corpus.dims()));
  if (t > n) {
    throw std::invalid_argument(
        "KMeans::fit: num_clusters exceeds corpus size");
  }
  if (n > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("KMeans::fit: corpus too large for std::uint32_t");
  }

  // List sizes, fixed up front: floor(n / t), and one more for the first
  // n % t lists.
  std::vector<std::size_t> list_size(t, n / t);
  for (std::size_t j = 0; j < n % t; ++j) {
    ++list_size[j];
  }

  // A node of the hierarchy: its points and the range of lists it owns.
  struct Node {
    std::vector<std::uint32_t> ids;
    std::size_t first_list;
    std::size_t num_lists;
  };
  std::vector<Node> level;
  level.push_back(
      {.ids = std::vector<std::uint32_t>(n), .first_list = 0, .num_lists = t});
  std::iota(level.back().ids.begin(), level.back().ids.end(), std::uint32_t{0});

  // One level of the hierarchy at a time. Sibling nodes are independent and
  // split in parallel; each has its own generator, seeded from the seed and
  // the lists it owns, so the result does not depend on the thread count. A
  // level with one node leaves its threads to SplitBalanced's loops.
  std::vector<std::vector<std::uint32_t>> members(t);
  while (!level.empty()) {
    std::vector<std::vector<Node>> next(level.size());
#pragma omp parallel for schedule(dynamic, 1) if (level.size() > 1)
    for (std::size_t x = 0; x < level.size(); ++x) {
      Node& node = level[x];
      if (node.num_lists == 1) {
        members[node.first_list] = std::move(node.ids);
        continue;
      }
      // Child c owns a contiguous range of the node's lists; its size is
      // theirs.
      const std::size_t k = std::min(options_.branching, node.num_lists);
      std::vector<std::size_t> child_first(k);
      std::vector<std::size_t> child_lists(k);
      std::vector<std::size_t> child_size(k, 0);
      std::size_t list = node.first_list;
      for (std::size_t c = 0; c < k; ++c) {
        child_first[c] = list;
        child_lists[c] = node.num_lists / k + (c < node.num_lists % k ? 1 : 0);
        for (std::size_t j = 0; j < child_lists[c]; ++j) {
          child_size[c] += list_size[list + j];
        }
        list += child_lists[c];
      }
      std::seed_seq seq{static_cast<std::uint32_t>(options_.seed),
                        static_cast<std::uint32_t>(options_.seed >> 32),
                        static_cast<std::uint32_t>(node.first_list),
                        static_cast<std::uint32_t>(node.num_lists)};
      std::mt19937_64 rng(seq);
      std::vector<std::vector<std::uint32_t>> children = SplitBalanced(
          corpus, node.ids, child_size, options_.max_iterations, rng);
      for (std::size_t c = 0; c < k; ++c) {
        next[x].push_back({.ids = std::move(children[c]),
                           .first_list = child_first[c],
                           .num_lists = child_lists[c]});
      }
    }
    level.clear();
    for (std::vector<Node>& nodes : next) {
      for (Node& node : nodes) {
        level.push_back(std::move(node));
      }
    }
  }

  std::vector<std::optional<Cluster>> built(t);
#pragma omp parallel for schedule(dynamic, 64)
  for (std::size_t j = 0; j < t; ++j) {
    built[j].emplace(MakeCluster(std::move(members[j]), corpus));
  }
  std::vector<Cluster> clusters;
  clusters.reserve(t);
  for (std::optional<Cluster>& cluster : built) {
    clusters.push_back(std::move(*cluster));
  }
  return clusters;
}

}  // namespace caracal::server::index
