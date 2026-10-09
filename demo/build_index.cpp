// SPDX-License-Identifier: Apache-2.0
// Offline step: generates 100,000 random 128-d vectors, clusters them with
// k-means into an IVF index, and writes the serialized index to disk.
//
//   bazel run -c opt //demo:build_index -- [index_path]
//
// index_path defaults to /tmp/caracal_demo/index.bin.

#include <cstdio>
#include <exception>
#include <filesystem>
#include <utility>

#include "demo/demo_util.hpp"
#include "src/algo/kmeans.hpp"
#include "src/data/vector_generator.hpp"
#include "src/data/vector_table.hpp"
#include "src/io/write_io.hpp"
#include "src/ivf/ivf_index.hpp"

namespace {

constexpr std::size_t kNumVectors = 100'000;
constexpr std::size_t kDims = 128;
constexpr std::size_t kNumClusters = 316;  // about sqrt(N)

}  // namespace

int main(int argc, char** argv) {
  using namespace caracal;
  try {
    const std::filesystem::path path = demo::ResolvePath(argc, argv);

    demo::Stopwatch total;
    std::printf("Generating %zu vectors of %zu dims...\n", kNumVectors, kDims);
    data::VectorTable table(data::VectorGenerator(kDims, kNumVectors));

    std::printf("Clustering into %zu lists (k-means)...\n", kNumClusters);
    demo::Stopwatch kmeans_time;
    auto clusters =
        algo::KMeans({.num_clusters = kNumClusters, .max_iterations = 10})
            .fit(table);
    std::printf("  done in %.2f s\n", kmeans_time.Seconds());

    const ivf::IvfIndex index(std::move(clusters), std::move(table));

    std::filesystem::create_directories(path.parent_path());
    const auto bytes = index.serialize();
    io::WriteIO::Write(path, bytes);

    std::printf("Wrote %s (%.1f MB) in %.2f s total\n", path.c_str(),
                static_cast<double>(bytes.size()) / 1e6, total.Seconds());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "build_index: %s\n", e.what());
    return 1;
  }
}
