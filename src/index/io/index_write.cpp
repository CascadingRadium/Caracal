#include "src/index/io/index_write.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <utility>
#include <vector>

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

  const std::size_t vectors_bytes = n * d * sizeof(std::float32_t);
  io::ByteWriter writer(format::SerializedSize(nc, n, d) - vectors_bytes);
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
  const std::vector<std::uint8_t> head = std::move(writer).Take();
  io::WriteIO out(path);
  out.Write(head);
  out.CopyFrom(corpus.fd(), corpus.offset(), corpus.byte_size());
  out.Close();
}

}  // namespace caracal::index
