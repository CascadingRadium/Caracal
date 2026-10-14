#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <utility>

#include "demo/demo_util.hpp"
#include "demo/fvecs/fvecs.hpp"
#include "demo/random/synthetic_corpus.hpp"
#include "src/common/io/read_io.hpp"
#include "src/server/index/corpus.hpp"
#include "src/server/index/index.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/offline/kmeans.hpp"

namespace {

constexpr std::size_t kNumVectors = 100'000;
constexpr std::size_t kDims = 128;
constexpr float kFvecsScale = 1.0F / 255.0F;

caracal::server::index::Corpus LoadCorpus(
    int argc, char** argv, const std::filesystem::path& index_path) {
  using namespace caracal;
  std::filesystem::path scratch = index_path;
  scratch += ".corpus";
  std::filesystem::create_directories(scratch.parent_path());

  std::size_t dims = kDims;
  if (argc > 2) {
    const auto fvecs = demo::ResolveRelative(argv[2]);
    const std::size_t max_rows = argc > 3
                                     ? std::strtoull(argv[3], nullptr, 10)
                                     : std::numeric_limits<std::size_t>::max();
    std::printf("Reading %s...\n", fvecs.c_str());
    dims = demo::ImportFvecs(fvecs, scratch, max_rows, kFvecsScale);
  } else {
    std::printf("Generating %zu vectors of %zu dims...\n", kNumVectors, kDims);
    demo::GenerateCorpus(scratch, kDims, kNumVectors);
  }
  server::index::Corpus corpus(
      common::io::ReadIO(scratch, common::io::ReadMode::kMap), dims);
  std::filesystem::remove(scratch);
  return corpus;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace caracal;
  try {
    const std::filesystem::path path = demo::ResolvePath(argc, argv);

    demo::Stopwatch total;
    const server::index::Corpus corpus = LoadCorpus(argc, argv, path);
    const auto num_clusters = static_cast<std::size_t>(
        std::lround(std::sqrt(static_cast<double>(corpus.size()))));
    std::printf("%zu vectors x %zu dims\n", corpus.size(), corpus.dims());

    std::printf("Clustering into %zu lists (k-means)...\n", num_clusters);
    demo::Stopwatch kmeans_time;
    auto clusters = server::offline::KMeans(
                        {.num_clusters = num_clusters, .max_iterations = 10})
                        .fit(corpus);
    std::printf("  done in %.2f s\n", kmeans_time.Seconds());

    std::filesystem::create_directories(path.parent_path());
    server::index::WriteIndex(path, clusters, corpus);

    std::printf("Wrote %s (%.1f MB) in %.2f s total\n", path.c_str(),
                static_cast<double>(std::filesystem::file_size(path)) / 1e6,
                total.Seconds());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "build_index: %s\n", e.what());
    return 1;
  }
}
