#include "src/server/index/import.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <utility>

#include "src/common/io/read_io.hpp"

namespace caracal::server::index {

Corpus Import(const std::filesystem::path& fvecs, std::uint64_t end) {
  common::io::ReadIO log(fvecs);
  const std::span<const std::uint8_t> bytes = log.bytes();
  if (end > bytes.size()) {
    throw std::invalid_argument("Import: " + fvecs.string() +
                                " is shorter than the committed end");
  }
  std::size_t dims = 0;
  std::size_t rows = 0;
  std::uint64_t at = 0;
  while (at < end) {
    std::int32_t d = 0;
    if (end - at < sizeof(d)) {
      throw std::invalid_argument("Import: truncated dimension field in " +
                                  fvecs.string());
    }
    std::memcpy(&d, bytes.data() + at, sizeof(d));
    if (d <= 0 || (dims != 0 && static_cast<std::size_t>(d) != dims)) {
      throw std::invalid_argument("Import: bad or inconsistent dimension in " +
                                  fvecs.string());
    }
    dims = static_cast<std::size_t>(d);
    at += sizeof(d);
    if (end - at < dims * sizeof(std::float32_t)) {
      throw std::invalid_argument("Import: truncated record in " +
                                  fvecs.string());
    }
    at += dims * sizeof(std::float32_t);
    ++rows;
  }
  if (dims == 0) {
    throw std::invalid_argument("Import: no vectors in " + fvecs.string());
  }
  return {std::move(log),
          dims,
          {.num_rows = rows, .stride = dims + 1, .offset = 1}};
}

}  // namespace caracal::server::index
