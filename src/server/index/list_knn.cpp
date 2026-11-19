#include "src/server/index/list_knn.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace caracal::server::index {
namespace {

constexpr std::size_t kRowBlock = 16;

std::float32_t SquaredDistance(const std::float32_t* a,
                               const std::float32_t* b, std::size_t dims) {
  float sum = 0.0F;
#pragma omp simd reduction(+ : sum)
  for (std::size_t t = 0; t < dims; ++t) {
    const float diff = static_cast<float>(a[t]) - static_cast<float>(b[t]);
    sum += diff * diff;
  }
  return static_cast<std::float32_t>(sum);
}

bool Closer(const ListNeighbor& x, const ListNeighbor& y) {
  return x.squared_distance < y.squared_distance ||
         (x.squared_distance == y.squared_distance && x.list < y.list);
}

}  // namespace

std::vector<ListNeighbor> NearestLists(std::span<const Cluster> clusters,
                                       std::size_t m) {
  const std::size_t n = clusters.size();
  if (m == 0 || m > n) {
    throw std::invalid_argument("NearestLists: needs 0 < m <= num_lists");
  }
  if (n > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("NearestLists: list IDs must fit in uint32");
  }
  const std::size_t dims = clusters.front().dims();
  std::vector<std::float32_t> centroids;
  centroids.reserve(n * dims);
  for (const Cluster& cluster : clusters) {
    if (cluster.dims() != dims) {
      throw std::invalid_argument(
          "NearestLists: centroids differ in dimension");
    }
    centroids.insert(centroids.end(), cluster.centroid().begin(),
                     cluster.centroid().end());
  }
  std::vector<ListNeighbor> table(n * m);
#pragma omp parallel
  {
    std::vector<std::float32_t> distances(kRowBlock * n);
    std::vector<ListNeighbor> nearest;
    nearest.reserve(m);
#pragma omp for schedule(dynamic, 1)
    for (std::size_t first = 0; first < n; first += kRowBlock) {
      const std::size_t rows = std::min(kRowBlock, n - first);
      for (std::size_t j = 0; j < n; ++j) {
        const std::float32_t* other = &centroids[j * dims];
        for (std::size_t r = 0; r < rows; ++r) {
          distances[r * n + j] =
              SquaredDistance(&centroids[(first + r) * dims], other, dims);
        }
      }
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t i = first + r;
        nearest.clear();
        for (std::size_t j = 0; j < n && m > 1; ++j) {
          const ListNeighbor other{distances[r * n + j],
                                   static_cast<std::uint32_t>(j)};
          if (j == i) {
            continue;
          }
          if (nearest.size() < m - 1) {
            nearest.push_back(other);
            std::ranges::push_heap(nearest, Closer);
          } else if (Closer(other, nearest.front())) {
            std::ranges::pop_heap(nearest, Closer);
            nearest.back() = other;
            std::ranges::push_heap(nearest, Closer);
          }
        }
        std::ranges::sort_heap(nearest, Closer);
        ListNeighbor* row = &table[i * m];
        row[0] = {0.0F32, static_cast<std::uint32_t>(i)};
        std::ranges::copy(nearest, row + 1);
      }
    }
  }
  return table;
}

}  // namespace caracal::server::index
