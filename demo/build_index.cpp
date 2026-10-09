#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <utility>

#include "demo/demo_util.hpp"
#include "demo/fvecs/fvecs.hpp"
#include "demo/random/vector_generator.hpp"
#include "src/algo/kmeans.hpp"
#include "src/index/corpus.hpp"
#include "src/index/index.hpp"
#include "src/index/io/index_write.hpp"

namespace {

constexpr std::size_t kNumVectors = 100'000;
constexpr std::size_t kDims = 128;
constexpr float kFvecsScale = 1.0F / 255.0F;

caracal::demo::FvecsCorpus LoadCorpus(int argc, char** argv) {
  if (argc > 2) {
    const auto fvecs = caracal::demo::ResolveRelative(argv[2]);
    const std::size_t max_rows = argc > 3
                                     ? std::strtoull(argv[3], nullptr, 10)
                                     : std::numeric_limits<std::size_t>::max();
    std::printf("Reading %s...\n", fvecs.c_str());
    return caracal::demo::ReadFvecs(fvecs, max_rows, kFvecsScale);
  }
  std::printf("Generating %zu vectors of %zu dims...\n", kNumVectors, kDims);
  return {kDims, caracal::demo::VectorGenerator(kDims, kNumVectors).release()};
}

}  // namespace

int main(int argc, char** argv) {
  using namespace caracal;
  try {
    const std::filesystem::path path = demo::ResolvePath(argc, argv);

    demo::Stopwatch total;
    const demo::FvecsCorpus loaded = LoadCorpus(argc, argv);
    const index::Corpus table(loaded.dims, loaded.values);
    const auto num_clusters = static_cast<std::size_t>(
        std::lround(std::sqrt(static_cast<double>(table.size()))));
    std::printf("%zu vectors x %zu dims\n", table.size(), table.dims());

    std::printf("Clustering into %zu lists (k-means)...\n", num_clusters);
    demo::Stopwatch kmeans_time;
    auto clusters =
        algo::KMeans({.num_clusters = num_clusters, .max_iterations = 10})
            .fit(table);
    std::printf("  done in %.2f s\n", kmeans_time.Seconds());

    std::filesystem::create_directories(path.parent_path());
    index::WriteIndex(path, clusters, table);

    std::printf("Wrote %s (%.1f MB) in %.2f s total\n", path.c_str(),
                static_cast<double>(std::filesystem::file_size(path)) / 1e6,
                total.Seconds());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "build_index: %s\n", e.what());
    return 1;
  }
}
