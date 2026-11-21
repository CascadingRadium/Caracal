#include "src/server/testing/temp_corpus.hpp"

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "src/common/io/read_io.hpp"
#include "src/common/io/write_io.hpp"

namespace caracal::server::testing {

index::Corpus TempCorpus(std::size_t dims,
                         std::span<const std::float32_t> values) {
  if (dims == 0 || values.empty() || values.size() % dims != 0) {
    throw std::invalid_argument(
        "Corpus: values must be a non-zero multiple of dims");
  }
  static std::atomic<std::uint64_t> counter{0};
  const auto path = std::filesystem::temp_directory_path() /
                    ("caracal_corpus_" + std::to_string(::getpid()) + "_" +
                     std::to_string(counter.fetch_add(1)) + ".bin");
  {
    common::io::WriteIO out(path);
    out.Write({reinterpret_cast<const std::uint8_t*>(values.data()),
               values.size_bytes()});
    out.Close();
  }
  std::error_code ignored;
  try {
    common::io::ReadIO file(path);
    std::filesystem::remove(path, ignored);
    return index::Corpus(
        std::move(file), dims,
        {.num_rows = values.size() / dims, .stride = dims, .offset = 0});
  } catch (...) {
    std::filesystem::remove(path, ignored);
    throw;
  }
}

}  // namespace caracal::server::testing
