#include "src/server/index/io/index_read.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "src/common/io/bytes.hpp"
#include "src/server/index/io/index_format.hpp"

namespace caracal::server::index {

using common::io::ByteReader;

using format::CheckPartition;
using format::SerializedSize;
using format::U32;

namespace {

struct Header {
  std::size_t nc;  // lists
  std::size_t n;   // vectors
  std::size_t d;   // dimension
};

Header ReadHeader(std::span<const std::uint8_t> bytes) {
  ByteReader reader(bytes);
  const Header h{reader.Get<U32>(), reader.Get<U32>(), reader.Get<U32>()};
  if (h.nc == 0 || h.n == 0 || h.d == 0) {
    throw std::invalid_argument("Index: NC, N and D must all be > 0");
  }
  if (bytes.size() != SerializedSize(h.nc, h.n, h.d)) {
    throw std::invalid_argument(
        "Index: byte length does not match the NC, N, D header");
  }
  return h;
}

}  // namespace

std::vector<Cluster> ReadClusters(std::span<const std::uint8_t> bytes) {
  const auto [nc, n, d] = ReadHeader(bytes);
  ByteReader reader(bytes);
  (void)reader.Get<U32>();  // NC, N, D: already read by ReadHeader
  (void)reader.Get<U32>();
  (void)reader.Get<U32>();

  std::vector<std::float32_t> centroids(nc * d);
  reader.GetAll(std::span<std::float32_t>(centroids));

  std::vector<U32> sizes(nc);
  reader.GetAll(std::span<U32>(sizes));
  std::size_t total = 0;
  for (const U32 size : sizes) {
    total += size;
  }
  if (total != n) {
    throw std::invalid_argument("Index: list sizes do not sum to N");
  }

  std::vector<std::uint32_t> ids(n);
  reader.GetAll(std::span<std::uint32_t>(ids));

  std::vector<Cluster> clusters;
  clusters.reserve(nc);
  std::size_t offset = 0;
  for (std::size_t j = 0; j < nc; ++j) {
    clusters.emplace_back(
        std::vector<std::float32_t>(centroids.begin() + j * d,
                                    centroids.begin() + (j + 1) * d),
        std::vector<std::uint32_t>(ids.begin() + offset,
                                   ids.begin() + offset + sizes[j]));
    offset += sizes[j];
  }
  CheckPartition(clusters, n, d);
  return clusters;
}

std::size_t VectorsDims(std::span<const std::uint8_t> bytes) {
  return ReadHeader(bytes).d;
}

std::size_t VectorsOffset(std::span<const std::uint8_t> bytes) {
  const auto [nc, n, d] = ReadHeader(bytes);
  return bytes.size() - (n * d * sizeof(std::float32_t));
}

std::span<const std::uint32_t> VectorIDs(std::span<const std::uint8_t> bytes) {
  const auto [nc, n, d] = ReadHeader(bytes);
  const std::size_t offset = VectorsOffset(bytes) - (n * sizeof(U32));
  return {reinterpret_cast<const std::uint32_t*>(bytes.data() + offset), n};
}

}  // namespace caracal::server::index
