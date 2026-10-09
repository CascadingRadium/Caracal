#include "src/algo/kmeans.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <utility>

#include "src/utils/distance.hpp"

namespace caracal::algo {

namespace {

using index::Cluster;
using index::Corpus;
using utils::L2Squared;

using Span = std::span<const std::float32_t>;

constexpr std::size_t kUnassigned = std::numeric_limits<std::size_t>::max();

// k-means++ seeding: picks `m` row indices, each next one with probability
// proportional to its squared distance from the nearest seed chosen so far.
std::vector<std::size_t> SeedPlusPlus(const Corpus& table, std::size_t m,
                                      std::mt19937_64& rng) {
  const std::size_t n = table.size();
  std::uniform_int_distribution<std::size_t> pick_row(0, n - 1);
  std::uniform_real_distribution<double> unit(0.0, 1.0);

  std::vector<std::size_t> seeds;
  seeds.reserve(m);
  seeds.push_back(pick_row(rng));

  std::vector<double> min_dist(n);
  const Span first = table.vector(seeds.front());
#pragma omp parallel for
  for (std::size_t i = 0; i < n; ++i) {
    min_dist[i] = L2Squared(table.vector(i), first);
  }

  while (seeds.size() < m) {
    double total = 0.0;
    for (const double d : min_dist) {
      total += d;
    }

    std::size_t next = n - 1;
    if (total <= 0.0) {
      // Every row coincides with a seed already; any row is as good.
      next = pick_row(rng);
    } else {
      const double target = unit(rng) * total;
      double running = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        running += min_dist[i];
        if (running > target) {
          next = i;
          break;
        }
      }
    }
    seeds.push_back(next);

    const Span seed = table.vector(next);
#pragma omp parallel for
    for (std::size_t i = 0; i < n; ++i) {
      min_dist[i] = std::min(
          min_dist[i], static_cast<double>(L2Squared(table.vector(i), seed)));
    }
  }
  return seeds;
}

}  // namespace

KMeans::KMeans(KMeansOptions options) : options_(options) {
  if (options_.num_clusters == 0) {
    throw std::invalid_argument("KMeans: num_clusters must be > 0");
  }
  if (options_.max_iterations == 0) {
    throw std::invalid_argument("KMeans: max_iterations must be > 0");
  }
}

std::vector<Cluster> KMeans::fit(const Corpus& table) const {
  const std::size_t n = table.size();
  const std::size_t d = table.dims();
  const std::size_t m = options_.num_clusters;

  if (m > n) {
    throw std::invalid_argument("KMeans::fit: num_clusters exceeds table size");
  }
  if (n > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("KMeans::fit: table too large for std::uint32_t");
  }

  std::mt19937_64 rng(options_.seed);

  // Centroids, row-major: centroid j is centroids[j*d .. j*d + d).
  std::vector<std::float32_t> centroids(m * d);
  const std::vector<std::size_t> seeds = SeedPlusPlus(table, m, rng);
  for (std::size_t j = 0; j < m; ++j) {
    const Span row = table.vector(seeds[j]);
    std::copy(row.begin(), row.end(), centroids.begin() + j * d);
  }
  const auto centroid = [&](std::size_t j) {
    return Span(centroids.data() + j * d, d);
  };

  std::vector<std::size_t> labels(n, kUnassigned);
  std::vector<std::float32_t> best_dist(n);
  std::vector<std::size_t> counts(m);
  std::vector<double> sums(m * d);

  for (std::size_t iter = 0; iter < options_.max_iterations; ++iter) {
    // Assignment step: each vector moves to its nearest centroid.
    bool changed = false;
#pragma omp parallel for reduction(|| : changed)
    for (std::size_t i = 0; i < n; ++i) {
      const Span vec = table.vector(i);
      std::size_t best = 0;
      std::float32_t best_d = L2Squared(vec, centroid(0));
      for (std::size_t j = 1; j < m; ++j) {
        const std::float32_t dist = L2Squared(vec, centroid(j));
        if (dist < best_d) {
          best_d = dist;
          best = j;
        }
      }
      if (labels[i] != best) {
        labels[i] = best;
        changed = true;
      }
      best_dist[i] = best_d;
    }

    // Converged: memberships match the previous iteration, whose centroids
    // are already their members' means.
    if (!changed) {
      break;
    }

    // Refill empty clusters with the vector farthest from its centroid,
    // taken only from clusters that keep at least one member.
    std::fill(counts.begin(), counts.end(), 0);
    for (const std::size_t label : labels) {
      ++counts[label];
    }
    for (std::size_t j = 0; j < m; ++j) {
      if (counts[j] != 0) {
        continue;
      }
      std::size_t donor = kUnassigned;
      for (std::size_t i = 0; i < n; ++i) {
        if (counts[labels[i]] > 1 &&
            (donor == kUnassigned || best_dist[i] > best_dist[donor])) {
          donor = i;
        }
      }
      --counts[labels[donor]];
      labels[donor] = j;
      counts[j] = 1;
      best_dist[donor] = 0.0F32;
    }

    // Update step: each centroid becomes the mean of its members.
    std::fill(sums.begin(), sums.end(), 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      const Span vec = table.vector(i);
      double* sum = sums.data() + labels[i] * d;
      for (std::size_t k = 0; k < d; ++k) {
        sum[k] += static_cast<double>(vec[k]);
      }
    }
    for (std::size_t j = 0; j < m; ++j) {
      const double inv = 1.0 / static_cast<double>(counts[j]);
      for (std::size_t k = 0; k < d; ++k) {
        centroids[j * d + k] =
            static_cast<std::float32_t>(sums[j * d + k] * inv);
      }
    }
  }

  // Group vector IDs by cluster; ascending because i runs in order.
  std::vector<std::vector<std::uint32_t>> members(m);
  for (std::size_t i = 0; i < n; ++i) {
    members[labels[i]].push_back(static_cast<std::uint32_t>(i));
  }

  std::vector<Cluster> clusters;
  clusters.reserve(m);
  for (std::size_t j = 0; j < m; ++j) {
    const Span c = centroid(j);
    clusters.emplace_back(std::vector<std::float32_t>(c.begin(), c.end()),
                          std::move(members[j]));
  }
  return clusters;
}

}  // namespace caracal::algo
