#include "src/index/io/index_write.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/index/io/index_format.hpp"
#include "src/io/bytes.hpp"
#include "src/io/write_io.hpp"

namespace caracal::index {

void WriteIndex(const std::filesystem::path& path,
                std::span<const Cluster> clusters, const Corpus& corpus) {
  using format::U32;
  const std::size_t nc = clusters.size();
  const std::size_t n = corpus.size();
  const std::size_t d = corpus.dims();
  format::CheckPartition(clusters, n, d);
  constexpr std::size_t kMax = std::numeric_limits<U32>::max();
  if (nc > kMax || n > kMax || d > kMax) {
    throw std::length_error("WriteIndex: NC, N or D exceeds uint32");
  }

  io::ByteWriter writer(format::SerializedSize(nc, n, d));
  writer.Put(static_cast<U32>(nc));
  writer.Put(static_cast<U32>(n));
  writer.Put(static_cast<U32>(d));
  for (const Cluster& cluster : clusters) {
    writer.PutAll(cluster.centroid());
  }
  for (const Cluster& cluster : clusters) {
    writer.Put(static_cast<U32>(cluster.size()));
  }
  for (const Cluster& cluster : clusters) {
    writer.PutAll(cluster.members());
  }
  for (std::size_t i = 0; i < n; ++i) {
    writer.PutAll(corpus.vector(i));
  }
  io::WriteIO::Write(path, std::move(writer).Take());
}

}  // namespace caracal::index
