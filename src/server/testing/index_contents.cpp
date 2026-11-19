#include "src/server/testing/index_contents.hpp"

#include <utility>

#include "src/common/io/read_io.hpp"
#include "src/server/index/io/index_read.hpp"

namespace caracal::server::testing {

IndexContents ReadIndexContents(const std::filesystem::path& path) {
  common::io::ReadIO file(path);
  index::ParsedIndex parsed = index::ReadIndex(file.bytes());
  index::Corpus corpus(std::move(file), parsed.dims, parsed.vectors_offset,
                       parsed.ids);
  return {std::move(parsed.clusters), std::move(parsed.buckets),
          std::move(corpus)};
}

}  // namespace caracal::server::testing
