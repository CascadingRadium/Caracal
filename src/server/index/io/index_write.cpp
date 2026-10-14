#include "src/server/index/io/index_write.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <utility>
#include <vector>

#include "src/common/io/bytes.hpp"
#include "src/common/io/write_io.hpp"
#include "src/server/index/io/index_format.hpp"

namespace caracal::server::index {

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
  common::io::ByteWriter writer(format::SerializedSize(nc, n, d) -
                                vectors_bytes);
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
  common::io::WriteIO out(path);
  out.Write(head);
  const std::size_t vector_bytes = d * sizeof(std::float32_t);
  std::size_t run_start = 0;
  std::size_t run_length = 0;
  const auto flush = [&] {
    if (run_length > 0) {
      out.CopyFrom(corpus.fd(), corpus.offset() + run_start * vector_bytes,
                   run_length * vector_bytes);
    }
  };
  for (const Cluster& cluster : clusters) {
    for (const std::uint32_t id : cluster.members()) {
      if (run_length > 0 && id == run_start + run_length) {
        ++run_length;
      } else {
        flush();
        run_start = id;
        run_length = 1;
      }
    }
  }
  flush();
  out.Close();
}

}  // namespace caracal::server::index
