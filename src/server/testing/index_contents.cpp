#include "src/server/testing/index_contents.hpp"

#include <utility>

#include "src/common/io/read_io.hpp"
#include "src/server/index/io/index_read.hpp"

namespace caracal::server::testing {

IndexContents ReadIndexContents(const std::filesystem::path& path) {
  const common::io::ReadIO file(path);
  index::ParsedIndex parsed = index::ReadIndex(file.bytes());
  return {std::move(parsed.clusters), std::move(parsed.buckets)};
}

}  // namespace caracal::server::testing
