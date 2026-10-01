// SPDX-License-Identifier: Apache-2.0
// Online step: spins up the query layer on an index built by build_index and
// exercises both APIs.
//
//   bazel run -c opt //demo:query_demo -- [index_path]
//
// Shows that opening the index copies only the metadata (resident memory
// barely moves) while the vectors are served from the memory-mapped file.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdfloat>
#include <vector>

#include "demo/demo_util.hpp"
#include "src/api/query_service.hpp"
#include "src/data/distance.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"

namespace {

constexpr std::size_t kK = 10;
constexpr std::size_t kNprobe = 32;
constexpr std::size_t kNumQueries = 200;

void PrintVector(const std::vector<std::float32_t>& v) {
  std::printf("[");
  for (std::size_t i = 0; i < std::min<std::size_t>(v.size(), 4); ++i) {
    std::printf("%s%.3f", i == 0 ? "" : ", ", static_cast<double>(v[i]));
  }
  std::printf(", ...]");
}

}  // namespace

int main(int argc, char** argv) {
  using namespace caracal;
  try {
    const auto path = demo::ResolvePath(argc, argv);
    const double rss_before = demo::ResidentMb();

    // ---- Init: map the file, copy the metadata, start serving.
    demo::Stopwatch open_time;
    const api::QueryService service =
        api::QueryService::Open(path, {.nprobe = kNprobe});
    const double open_seconds = open_time.Seconds();
    const double rss_after_open = demo::ResidentMb();

    std::printf("Opened %s in %.3f s\n", path.c_str(), open_seconds);
    std::printf("  %zu vectors x %zu dims, %zu lists, nprobe %zu\n",
                service.num_vectors(), service.dims(), service.num_lists(),
                service.nprobe());
    std::printf("  vectors served from mmap: %s\n",
                service.vectors_mapped() ? "yes" : "no");
    std::printf("  resident memory: %.1f MB before open, %.1f MB after "
                "(file holds %.1f MB of vectors)\n\n",
                rss_before, rss_after_open,
                static_cast<double>(service.num_vectors() * service.dims() * 4) /
                    1e6);

    // Queries: random vectors from a different seed than the database.
    const data::VectorTable queries(
        data::VectorGenerator(service.dims(), kNumQueries, /*seed=*/2026));

    // ---- API 1: search returns IDs only.
    const auto first = service.Search(queries.row(0), kK);
    std::printf("API 1  Search(query 0, k=%zu) -> IDs:", kK);
    for (const auto id : first) {
      std::printf(" %u", id);
    }
    std::printf("\n");

    // ---- API 2: fetch the actual vectors for the top 3 IDs.
    const std::vector<data::VectorId> top3(first.begin(),
                                           first.begin() + std::min<std::size_t>(3, first.size()));
    const auto vectors = service.GetVectors(top3);
    std::printf("API 2  GetVectors(top 3):\n");
    for (std::size_t i = 0; i < vectors.size(); ++i) {
      std::printf("  id %6u  ", top3[i]);
      PrintVector(vectors[i]);
      std::printf("  dist^2 = %.3f\n",
                  static_cast<double>(data::L2Squared(vectors[i], queries.row(0))));
    }

    // ---- Throughput.
    demo::Stopwatch search_time;
    std::vector<std::vector<data::VectorId>> results;
    results.reserve(kNumQueries);
    for (std::size_t q = 0; q < kNumQueries; ++q) {
      results.push_back(service.Search(queries.row(q), kK));
    }
    const double per_query_ms = search_time.Seconds() * 1e3 / kNumQueries;
    std::printf("\n%zu searches: %.3f ms per query; resident memory now %.1f MB\n",
                kNumQueries, per_query_ms, demo::ResidentMb());

    // ---- Recall@k against an exact scan (reads every vector through API 2).
    std::vector<data::VectorId> all_ids(service.num_vectors());
    for (std::size_t i = 0; i < all_ids.size(); ++i) {
      all_ids[i] = static_cast<data::VectorId>(i);
    }
    const auto all = service.GetVectors(all_ids);
    std::size_t hits = 0;
    for (std::size_t q = 0; q < kNumQueries; ++q) {
      std::vector<std::pair<std::float32_t, data::VectorId>> exact;
      exact.reserve(all.size());
      for (std::size_t i = 0; i < all.size(); ++i) {
        exact.emplace_back(data::L2Squared(all[i], queries.row(q)),
                           static_cast<data::VectorId>(i));
      }
      std::partial_sort(exact.begin(), exact.begin() + kK, exact.end());
      for (std::size_t r = 0; r < kK; ++r) {
        hits += std::ranges::count(results[q], exact[r].second);
      }
    }
    std::printf("recall@%zu at nprobe %zu: %.3f  (uniform random data has no "
                "cluster structure; real data scores far higher)\n",
                kK, service.nprobe(),
                static_cast<double>(hits) / static_cast<double>(kNumQueries * kK));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "query_demo: %s\n", e.what());
    std::fprintf(stderr, "Build the index first: bazel run -c opt //demo:build_index\n");
    return 1;
  }
}
