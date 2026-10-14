#include "demo/random/synthetic_corpus.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/common/io/read_io.hpp"
#include "src/common/util/random.hpp"
#include "src/server/index/corpus.hpp"
#include "src/testing/check.hpp"

namespace {

using caracal::testing::Throws;

using caracal::common::io::ReadIO;
using caracal::common::io::ReadMode;
using caracal::demo::GenerateCorpus;
using caracal::server::index::Corpus;

std::filesystem::path TempPath(const char* name) {
  return caracal::testing::TempDir() / name;
}

Corpus Generate(
    const char* name, std::size_t dims, std::size_t num_vecs,
    std::uint64_t seed = caracal::common::util::kDefaultRandomSeed) {
  const auto path = TempPath(name);
  GenerateCorpus(path, dims, num_vecs, seed);
  return Corpus(ReadIO(path, ReadMode::kMap), dims);
}

void TestShapeAndRange() {
  const Corpus corpus = Generate("synth_shape.bin", 8, 100);
  EXPECT(corpus.dims() == 8);
  EXPECT(corpus.size() == 100);
  for (std::uint32_t i = 0; i < corpus.size(); ++i) {
    for (const std::float32_t v : corpus.vector(i)) {
      EXPECT(v >= 0.0F32 && v < 1.0F32);
    }
  }
}

void TestMatchesUniformTable() {
  constexpr std::size_t kDims = 128;
  constexpr std::size_t kNumVecs = 20'000;
  const Corpus corpus = Generate("synth_match.bin", kDims, kNumVecs, 7);
  const auto expected = caracal::common::util::UniformTable(kDims, kNumVecs, 7);
  EXPECT(corpus.size() == kNumVecs);
  for (std::uint32_t i = 0; i < corpus.size(); ++i) {
    const auto row = corpus.vector(i);
    for (std::size_t j = 0; j < kDims; ++j) {
      EXPECT(row[j] == expected[i * kDims + j]);
    }
  }
}

void TestDeterministicPerSeed() {
  const Corpus a = Generate("synth_a.bin", 16, 200, 7);
  const Corpus b = Generate("synth_b.bin", 16, 200, 7);
  const Corpus c = Generate("synth_c.bin", 16, 200, 8);
  EXPECT(a.vector(199)[15] == b.vector(199)[15]);
  EXPECT(a.vector(0)[0] == b.vector(0)[0]);
  EXPECT(a.vector(0)[0] != c.vector(0)[0]);
}

void TestRejectsBadArguments() {
  const auto path = TempPath("synth_bad.bin");
  EXPECT(Throws<std::invalid_argument>([&] { GenerateCorpus(path, 0, 10); }));
  EXPECT(Throws<std::invalid_argument>([&] { GenerateCorpus(path, 10, 0); }));
  EXPECT(Throws<std::length_error>(
      [&] { GenerateCorpus(path, static_cast<std::size_t>(-1), 2); }));
  EXPECT(!std::filesystem::exists(path));
}

}  // namespace

int main() {
  TestShapeAndRange();
  TestMatchesUniformTable();
  TestDeterministicPerSeed();
  TestRejectsBadArguments();
  std::puts("synthetic_corpus_test: all checks passed");
  return 0;
}
