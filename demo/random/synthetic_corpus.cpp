#include "demo/random/synthetic_corpus.hpp"

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/common/io/write_io.hpp"

namespace caracal::demo {

namespace {

constexpr std::size_t kChunkValues = std::size_t{1} << 20;  // 4 MiB of float32

}  // namespace

void GenerateCorpus(const std::filesystem::path& out, std::size_t dims,
                    std::size_t num_vecs, std::uint64_t seed) {
  if (dims == 0 || num_vecs == 0) {
    throw std::invalid_argument(
        "GenerateCorpus: dims and num_vecs must be > 0");
  }
  if (num_vecs > std::numeric_limits<std::size_t>::max() / dims) {
    throw std::length_error("GenerateCorpus: dims * num_vecs overflows size_t");
  }

  common::io::WriteIO corpus(out);
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> uniform(0.0F, 1.0F);

  std::size_t left = dims * num_vecs;
  std::vector<std::float32_t> chunk(std::min(left, kChunkValues));
  while (left > 0) {
    const std::size_t count = std::min(left, chunk.size());
    for (std::size_t i = 0; i < count; ++i) {
      chunk[i] = static_cast<std::float32_t>(uniform(rng));
    }
    corpus.Write({reinterpret_cast<const std::uint8_t*>(chunk.data()),
                  count * sizeof(std::float32_t)});
    left -= count;
  }
  corpus.Close();
}

}  // namespace caracal::demo
