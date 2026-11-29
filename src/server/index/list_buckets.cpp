#include "src/server/index/list_buckets.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "src/common/pir/cuckoo_layout.hpp"
#include "src/server/index/list_knn.hpp"

namespace caracal::server::index {
namespace {

constexpr std::size_t kPasses = 4;
constexpr std::size_t kSwapTargets = 2;
constexpr double kMinGain = 1e-9;
constexpr std::uint32_t kUnplaced = std::numeric_limits<std::uint32_t>::max();

std::vector<float> RankWeights(std::size_t m) {
  std::vector<float> weight(m);
  for (std::size_t r = 0; r < m; ++r) {
    weight[r] =
        static_cast<float>(1.0 / std::log(static_cast<double>(r) + 2.0));
  }
  return weight;
}

std::vector<std::size_t> Capacities(const common::pir::BucketLayout& layout) {
  std::vector<std::size_t> capacity(layout.num_buckets());
  for (std::size_t b = 0; b < capacity.size(); ++b) {
    capacity[b] = layout.bucket_size(b);
  }
  return capacity;
}

std::vector<std::uint32_t> GreedyBuckets(
    std::span<const ListNeighbor> table,
    const common::pir::BucketLayout& layout) {
  const std::size_t n = layout.num_lists();
  const std::size_t m = layout.num_buckets();
  std::vector<std::size_t> rev_start(n + 1, 0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t r = 1; r < m; ++r) {
      ++rev_start[table[i * m + r].list + 1];
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    rev_start[i + 1] += rev_start[i];
  }
  std::vector<std::uint32_t> rev(rev_start[n]);
  std::vector<std::size_t> next(rev_start.begin(), rev_start.end() - 1);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t r = 1; r < m; ++r) {
      rev[next[table[i * m + r].list]++] = static_cast<std::uint32_t>(i);
    }
  }
  const std::vector<std::size_t> capacity = Capacities(layout);
  std::vector<std::size_t> load(m, 0);
  const std::vector<float> weight = RankWeights(m);
  std::vector<std::uint32_t> order(n);
  std::iota(order.begin(), order.end(), std::uint32_t{0});
  std::ranges::stable_sort(order, [&](std::uint32_t x, std::uint32_t y) {
    return rev_start[x + 1] - rev_start[x] > rev_start[y + 1] - rev_start[y];
  });
  std::vector<double> score(m);
  std::vector<std::uint32_t> bucket_of(n, kUnplaced);
  for (const std::uint32_t i : order) {
    std::ranges::fill(score, 0.0);
    const auto count_row = [&](std::size_t row) {
      const ListNeighbor* cells = &table[row * m];
      std::size_t rank = 0;
      while (cells[rank].list != i) {
        ++rank;
      }
      for (std::size_t r = 0; r < m; ++r) {
        const std::uint32_t u = cells[r].list;
        if (u != i && bucket_of[u] != kUnplaced) {
          score[bucket_of[u]] += static_cast<double>(weight[rank]) * weight[r];
        }
      }
    };
    count_row(i);
    for (std::size_t e = rev_start[i]; e < rev_start[i + 1]; ++e) {
      count_row(rev[e]);
    }
    std::size_t best = m;
    for (std::size_t b = 0; b < m; ++b) {
      if (load[b] == capacity[b]) {
        continue;
      }
      if (best == m || score[b] < score[best] ||
          (score[b] == score[best] && load[b] < load[best])) {
        best = b;
      }
    }
    bucket_of[i] = static_cast<std::uint32_t>(best);
    ++load[best];
  }
  return bucket_of;
}

void ImproveBuckets(std::span<const ListNeighbor> table, std::size_t m,
                    std::vector<std::uint32_t>& bucket_of) {
  const std::size_t n = bucket_of.size();
  if (m < 2) {
    return;
  }
  const std::vector<float> rank_weight = RankWeights(m);
  std::vector<std::size_t> start(n + 1, 0);
  for (const ListNeighbor& cell : table) {
    ++start[cell.list + 1];
  }
  for (std::size_t u = 0; u < n; ++u) {
    start[u + 1] += start[u];
  }
  std::vector<std::uint32_t> row_of(table.size());
  std::vector<float> weight_of(table.size());
  std::vector<std::size_t> next(start.begin(), start.end() - 1);
  std::vector<float> sums(n * m, 0.0F);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t r = 0; r < m; ++r) {
      const std::uint32_t u = table[i * m + r].list;
      row_of[next[u]] = static_cast<std::uint32_t>(i);
      weight_of[next[u]] = rank_weight[r];
      ++next[u];
      sums[i * m + bucket_of[u]] += rank_weight[r];
    }
  }
  std::vector<double> self(n, 0.0);
  std::vector<std::vector<std::uint32_t>> members(m);
  std::vector<std::size_t> position(n);
  for (std::size_t u = 0; u < n; ++u) {
    for (std::size_t e = start[u]; e < start[u + 1]; ++e) {
      self[u] += static_cast<double>(weight_of[e]) * weight_of[e];
    }
    position[u] = members[bucket_of[u]].size();
    members[bucket_of[u]].push_back(static_cast<std::uint32_t>(u));
  }
  const auto move = [&](std::uint32_t u, std::size_t from, std::size_t to) {
    for (std::size_t e = start[u]; e < start[u + 1]; ++e) {
      sums[row_of[e] * m + from] -= weight_of[e];
      sums[row_of[e] * m + to] += weight_of[e];
    }
  };
  std::vector<double> gain(m);
  std::vector<float> own(n, 0.0F);
  std::vector<std::size_t> targets;
  for (std::size_t pass = 0; pass < kPasses; ++pass) {
    std::size_t swapped = 0;
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t a = bucket_of[j];
      std::ranges::fill(gain, 0.0);
      for (std::size_t e = start[j]; e < start[j + 1]; ++e) {
        const float* row = &sums[row_of[e] * m];
        const double w = weight_of[e];
        for (std::size_t c = 0; c < m; ++c) {
          gain[c] += w * row[c];
        }
      }
      targets.clear();
      for (std::size_t c = 0; c < m; ++c) {
        if (c != a) {
          targets.push_back(c);
        }
      }
      const std::size_t keep = std::min(kSwapTargets, targets.size());
      std::partial_sort(targets.begin(), targets.begin() + keep, targets.end(),
                        [&](std::size_t x, std::size_t y) {
                          return gain[x] < gain[y] ||
                                 (gain[x] == gain[y] && x < y);
                        });
      targets.resize(keep);
      const double leave = self[j] - gain[a];
      if (gain[targets.front()] + leave >= 0.0) {
        continue;
      }
      for (std::size_t e = start[j]; e < start[j + 1]; ++e) {
        own[row_of[e]] = weight_of[e];
      }
      double best = -kMinGain;
      std::uint32_t partner = kUnplaced;
      std::size_t target = a;
      for (const std::size_t t : targets) {
        for (const std::uint32_t k : members[t]) {
          double delta = gain[t] + leave;
          for (std::size_t e = start[k]; e < start[k + 1]; ++e) {
            const float* row = &sums[row_of[e] * m];
            delta += weight_of[e] *
                     (row[a] - row[t] + weight_of[e] - 2.0F * own[row_of[e]]);
          }
          if (delta < best) {
            best = delta;
            partner = k;
            target = t;
          }
        }
      }
      for (std::size_t e = start[j]; e < start[j + 1]; ++e) {
        own[row_of[e]] = 0.0F;
      }
      if (partner == kUnplaced) {
        continue;
      }
      ++swapped;
      move(static_cast<std::uint32_t>(j), a, target);
      move(partner, target, a);
      std::swap(members[a][position[j]], members[target][position[partner]]);
      std::swap(position[j], position[partner]);
      bucket_of[j] = static_cast<std::uint32_t>(target);
      bucket_of[partner] = static_cast<std::uint32_t>(a);
    }
    if (swapped == 0) {
      break;
    }
  }
}

}  // namespace

std::size_t DefaultNprobe(std::size_t num_lists) {
  const auto root = static_cast<std::size_t>(
      std::lround(std::sqrt(static_cast<double>(num_lists))));
  return std::max<std::size_t>(root, 1);
}

std::size_t DefaultNumBuckets(std::size_t num_lists) {
  return NumBucketsFor(num_lists, DefaultNprobe(num_lists));
}

std::size_t NumBucketsFor(std::size_t num_lists, std::size_t nprobe) {
  const std::size_t batch =
      std::clamp<std::size_t>(nprobe, 1, std::max<std::size_t>(num_lists, 1));
  return std::max<std::size_t>(
      std::min(common::pir::CuckooNumBuckets(batch), num_lists), 1);
}

ListBuckets::ListBuckets(std::size_t num_buckets,
                         std::vector<std::uint32_t> bucket_of)
    : layout_(bucket_of.size(), num_buckets),
      bucket_of_(std::move(bucket_of)),
      by_bucket_(bucket_of_.size()),
      starts_(num_buckets + 1, 0) {
  for (const std::uint32_t bucket : bucket_of_) {
    if (bucket >= num_buckets) {
      throw std::invalid_argument("ListBuckets: bucket out of range");
    }
    ++starts_[bucket + 1];
  }
  for (std::size_t b = 0; b < num_buckets; ++b) {
    if (starts_[b + 1] != layout_.bucket_size(b)) {
      throw std::invalid_argument(
          "ListBuckets: bucket sizes differ from the public layout");
    }
    starts_[b + 1] += starts_[b];
  }
  std::vector<std::size_t> next(starts_.begin(), starts_.end() - 1);
  for (std::size_t list = 0; list < bucket_of_.size(); ++list) {
    by_bucket_[next[bucket_of_[list]]++] = static_cast<std::uint32_t>(list);
  }
}

std::span<const std::uint32_t> ListBuckets::lists(std::size_t bucket) const {
  if (bucket >= layout_.num_buckets()) {
    throw std::out_of_range("ListBuckets: bucket out of range");
  }
  return std::span<const std::uint32_t>(by_bucket_)
      .subspan(starts_[bucket], starts_[bucket + 1] - starts_[bucket]);
}

ListBuckets AssignBuckets(std::span<const Cluster> clusters,
                          const BucketOptions& options) {
  const std::size_t num_lists = clusters.size();
  if (num_lists == 0) {
    throw std::invalid_argument("AssignBuckets: needs at least one list");
  }
  const std::size_t num_buckets =
      options.num_buckets.value_or(
          options.nprobe.has_value() ? NumBucketsFor(num_lists, *options.nprobe)
                                     : DefaultNumBuckets(num_lists));
  if (num_buckets == 0 || num_buckets > num_lists) {
    throw std::invalid_argument(
        "AssignBuckets: needs 0 < num_buckets <= num_lists");
  }
  const common::pir::BucketLayout layout(num_lists, num_buckets);
  const std::vector<ListNeighbor> table = NearestLists(clusters, num_buckets);
  std::vector<std::uint32_t> bucket_of = GreedyBuckets(table, layout);
  ImproveBuckets(table, num_buckets, bucket_of);
  return ListBuckets(num_buckets, std::move(bucket_of));
}

}  // namespace caracal::server::index
