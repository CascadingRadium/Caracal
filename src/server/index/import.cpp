#include "src/server/index/import.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <utility>
#include <vector>

#include "src/common/io/read_io.hpp"

namespace caracal::server::index {

namespace {

struct LogShape {
  std::size_t dims = 0;
  std::size_t rows = 0;
};

LogShape ScanLog(const common::io::ReadIO& log,
                 const std::filesystem::path& fvecs, std::uint64_t end) {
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
  return {.dims = dims, .rows = rows};
}

}  // namespace

Corpus Import(const std::filesystem::path& fvecs, std::uint64_t end) {
  common::io::ReadIO log(fvecs);
  const LogShape shape = ScanLog(log, fvecs, end);
  return {std::move(log),
          shape.dims,
          {.num_rows = shape.rows, .stride = shape.dims + 1, .offset = 1}};
}

Corpus Import(const std::filesystem::path& fvecs, std::uint64_t end,
              const std::filesystem::path& mutations,
              std::uint64_t mutations_end) {
  if (mutations_end == 0) {
    return Import(fvecs, end);
  }
  common::io::ReadIO log(fvecs);
  const LogShape shape = ScanLog(log, fvecs, end);
  common::io::ReadIO changes(mutations);
  const std::span<const std::uint8_t> bytes = changes.bytes();
  if (mutations_end > bytes.size()) {
    throw std::invalid_argument("Import: " + mutations.string() +
                                " is shorter than the committed end");
  }
  const std::size_t row_bytes =
      sizeof(std::int32_t) + shape.dims * sizeof(std::float32_t);
  const std::size_t vector_bytes = shape.dims * sizeof(std::float32_t);
  std::vector<const std::float32_t*> rows(shape.rows);
  for (std::size_t id = 0; id < shape.rows; ++id) {
    rows[id] = reinterpret_cast<const std::float32_t*>(
        log.bytes().data() + id * row_bytes + sizeof(std::int32_t));
  }
  std::uint64_t at = 0;
  while (at < mutations_end) {
    if (mutations_end - at < kMutationHeaderBytes) {
      throw std::invalid_argument("Import: truncated mutation in " +
                                  mutations.string());
    }
    std::uint32_t op = 0;
    std::uint32_t id = 0;
    std::memcpy(&op, bytes.data() + at, sizeof(op));
    std::memcpy(&id, bytes.data() + at + sizeof(op), sizeof(id));
    at += kMutationHeaderBytes;
    if (id >= shape.rows) {
      throw std::invalid_argument(
          "Import: mutation of a vector that is not in " + fvecs.string());
    }
    if (op == static_cast<std::uint32_t>(Mutation::kDelete)) {
      rows[id] = nullptr;
    } else if (op == static_cast<std::uint32_t>(Mutation::kUpdate)) {
      if (mutations_end - at < vector_bytes) {
        throw std::invalid_argument("Import: truncated update in " +
                                    mutations.string());
      }
      rows[id] = reinterpret_cast<const std::float32_t*>(bytes.data() + at);
      at += vector_bytes;
    } else {
      throw std::invalid_argument("Import: unknown mutation in " +
                                  mutations.string());
    }
  }
  if (std::ranges::all_of(
          rows, [](const std::float32_t* row) { return row == nullptr; })) {
    throw std::invalid_argument("Import: every vector in " + fvecs.string() +
                                " is deleted");
  }
  std::vector<common::io::ReadIO> files;
  files.reserve(2);
  files.push_back(std::move(log));
  files.push_back(std::move(changes));
  return {std::move(files), shape.dims, std::move(rows)};
}

}  // namespace caracal::server::index
