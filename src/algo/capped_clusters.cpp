// SPDX-License-Identifier: Apache-2.0
#include "src/algo/capped_clusters.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <stdfloat>
#include <utility>

#include "src/data/distance.hpp"

namespace caracal::algo {

namespace {

// Splits one coarse cluster's members into `chunks` groups of at most `cap`.
std::vector<std::vector<data::VectorId>> SplitOne(
    std::span<const data::VectorId> members, std::size_t chunks,
    std::size_t cap, std::size_t iterations, const data::VectorTable& table) {
  const std::size_t s = members.size();
  const std::size_t d = table.dims();
  if (chunks <= 1) {
    return {std::vector<data::VectorId>(members.begin(), members.end())};
  }

  // Centers start at evenly spaced members.
  std::vector<std::float32_t> centers(chunks * d);
  for (std::size_t c = 0; c < chunks; ++c) {
    const auto row = table.row(members[c * s / chunks]);
    std::copy(row.begin(), row.end(), centers.begin() + c * d);
  }

  std::vector<std::size_t> assign(s);
  std::vector<float> dist(s * chunks);
  std::vector<std::size_t> order(s);
  std::vector<std::size_t> by_dist(chunks);
  std::vector<std::size_t> load(chunks);
  for (std::size_t iter = 0; iter < iterations; ++iter) {
    for (std::size_t i = 0; i < s; ++i) {
      const auto p = table.row(members[i]);
      for (std::size_t c = 0; c < chunks; ++c) {
        dist[i * chunks + c] = static_cast<float>(data::L2Squared(
            p, std::span<const std::float32_t>(centers.data() + c * d, d)));
      }
    }
    // Most confident points (closest to their best center) choose first.
    std::vector<float> best(s);
    for (std::size_t i = 0; i < s; ++i) {
      best[i] = *std::min_element(dist.begin() + i * chunks,
                                  dist.begin() + (i + 1) * chunks);
    }
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) {
      return best[a] != best[b] ? best[a] < best[b] : a < b;
    });
    std::ranges::fill(load, 0);
    for (const std::size_t i : order) {
      std::iota(by_dist.begin(), by_dist.end(), std::size_t{0});
      const float* di = dist.data() + i * chunks;
      std::ranges::sort(by_dist, [&](std::size_t a, std::size_t b) {
        return di[a] != di[b] ? di[a] < di[b] : a < b;
      });
      for (const std::size_t c : by_dist) {
        if (load[c] < cap) {
          assign[i] = c;
          ++load[c];
          break;
        }
      }
    }
    // Centers move to their members' mean (an empty chunk keeps its center).
    std::vector<double> sum(chunks * d, 0.0);
    for (std::size_t i = 0; i < s; ++i) {
      const auto p = table.row(members[i]);
      for (std::size_t k = 0; k < d; ++k) {
        sum[assign[i] * d + k] += p[k];
      }
    }
    for (std::size_t c = 0; c < chunks; ++c) {
      if (load[c] == 0) continue;
      for (std::size_t k = 0; k < d; ++k) {
        centers[c * d + k] = static_cast<std::float32_t>(
            sum[c * d + k] / static_cast<double>(load[c]));
      }
    }
  }

  std::vector<std::vector<data::VectorId>> out(chunks);
  for (std::size_t i = 0; i < s; ++i) {
    out[assign[i]].push_back(members[i]);
  }
  std::erase_if(out, [](const auto& v) { return v.empty(); });
  for (auto& v : out) {
    std::ranges::sort(v);
  }
  return out;
}

data::Cluster MakeCluster(std::vector<data::VectorId> members,
                          const data::VectorTable& table) {
  const std::size_t d = table.dims();
  std::vector<double> sum(d, 0.0);
  for (const data::VectorId id : members) {
    const auto p = table.row(id);
    for (std::size_t k = 0; k < d; ++k) sum[k] += p[k];
  }
  std::vector<std::float32_t> centroid(d);
  for (std::size_t k = 0; k < d; ++k) {
    centroid[k] = static_cast<std::float32_t>(
        sum[k] / static_cast<double>(members.size()));
  }
  return data::Cluster(std::move(centroid), std::move(members));
}

}  // namespace

std::vector<data::Cluster> SplitCapped(const std::vector<data::Cluster>& coarse,
                                       const data::VectorTable& table,
                                       const CappedClustersOptions& options) {
  if (options.max_points == 0 || options.iterations == 0) {
    throw std::invalid_argument(
        "SplitCapped: max_points and iterations must be > 0");
  }
  std::size_t n = 0;
  for (const data::Cluster& c : coarse) {
    for (const data::VectorId id : c.members()) {
      if (id >= table.size()) {
        throw std::invalid_argument("SplitCapped: member ID out of range");
      }
    }
    n += c.size();
  }

  // Chunk count per coarse cluster: enough for the cap, and proportional to
  // its size so the total lands near target_clusters.
  std::vector<std::size_t> chunks(coarse.size());
  for (std::size_t j = 0; j < coarse.size(); ++j) {
    const std::size_t s = coarse[j].size();
    const std::size_t needed =
        (s + options.max_points - 1) / options.max_points;
    // round(s * target / n), in integers.
    const std::size_t wanted =
        n == 0 ? 0 : (s * options.target_clusters + n / 2) / n;
    chunks[j] = std::min(std::max({needed, wanted, std::size_t{1}}),
                         std::max<std::size_t>(s, 1));
  }

  std::vector<std::vector<std::vector<data::VectorId>>> parts(coarse.size());
#pragma omp parallel for schedule(dynamic)
  for (std::size_t j = 0; j < coarse.size(); ++j) {
    if (!coarse[j].empty()) {
      parts[j] = SplitOne(coarse[j].members(), chunks[j], options.max_points,
                          options.iterations, table);
    }
  }

  std::vector<data::Cluster> out;
  for (auto& groups : parts) {
    for (auto& members : groups) {
      out.push_back(MakeCluster(std::move(members), table));
    }
  }
  return out;
}

}  // namespace caracal::algo
