#include "src/server/index/io/index_read.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/common/io/bytes.hpp"
#include "src/server/index/io/index_format.hpp"

namespace caracal::server::index {

using common::io::ByteReader;

using format::CheckPartition;
using format::ComputeLayout;
using format::Layout;
using format::PirShape;
using format::U32;
using format::U64;

namespace {

struct Header {
  std::size_t nc;
  std::size_t n;
  std::size_t d;
  std::size_t num_buckets;
  PirShape pir;
  Layout layout;
};

Header ReadHeader(std::span<const std::uint8_t> bytes) {
  ByteReader reader(bytes);
  Header h{.nc = reader.Get<U32>(),
           .n = reader.Get<U32>(),
           .d = reader.Get<U32>(),
           .num_buckets = 0,
           .pir = {},
           .layout = {}};
  if (h.nc == 0 || h.n == 0 || h.d == 0) {
    throw std::invalid_argument("Index: NC, N and D must all be > 0");
  }
  const std::size_t buckets =
      ComputeLayout(h.nc, h.n, h.d, format::kCuckooBuckets, {}).buckets;
  if (bytes.size() < buckets + sizeof(U32)) {
    throw std::invalid_argument(
        "Index: byte length does not match the NC, N, D header");
  }
  h.num_buckets = ByteReader(bytes.subspan(buckets)).Get<U32>();
  const std::size_t pir_header =
      ComputeLayout(h.nc, h.n, h.d, h.num_buckets, {}).pir_header;
  if (bytes.size() < pir_header) {
    throw std::invalid_argument(
        "Index: byte length does not match the NC, N, D header");
  }
  ByteReader pir(bytes.subspan(pir_header));
  h.pir = {.element_coeffs = pir.Get<U32>(),
           .poly_degree = pir.Get<U32>(),
           .num_moduli = pir.Get<U32>()};
  h.layout = ComputeLayout(h.nc, h.n, h.d, h.num_buckets, h.pir);
  if (bytes.size() != h.layout.total) {
    throw std::invalid_argument(
        "Index: byte length does not match the NC, N, D and PIR headers");
  }
  return h;
}

std::vector<Cluster> ReadClusters(std::span<const std::uint8_t> bytes,
                                  const Header& h) {
  const std::size_t nc = h.nc;
  const std::size_t n = h.n;
  const std::size_t d = h.d;
  ByteReader reader(bytes.subspan(h.layout.centroids));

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

std::optional<ListBuckets> ReadBuckets(std::span<const std::uint8_t> bytes,
                                       const Header& h) {
  if (h.num_buckets == format::kCuckooBuckets) {
    return std::nullopt;
  }
  ByteReader reader(bytes.subspan(h.layout.buckets + sizeof(U32)));
  std::vector<std::uint32_t> bucket_of(h.nc);
  reader.GetAll(std::span<std::uint32_t>(bucket_of));
  return ListBuckets(h.num_buckets, std::move(bucket_of));
}

PirSection ReadPirSection(std::span<const std::uint8_t> bytes,
                          const Header& h) {
  PirSection out{.element_coeffs = h.pir.element_coeffs,
                 .poly_degree = h.pir.poly_degree,
                 .moduli = std::vector<std::uint64_t>(h.pir.num_moduli),
                 .words = {}};
  if (out.element_coeffs == 0) {
    return out;
  }
  ByteReader reader(bytes.subspan(h.layout.pir_header + 3 * sizeof(U32)));
  reader.GetAll(std::span<std::uint64_t>(out.moduli));
  const std::uint8_t* words = bytes.data() + h.layout.pir_words;
  if (reinterpret_cast<std::uintptr_t>(words) % alignof(U64) != 0) {
    throw std::invalid_argument(
        "Index: PIR database words are not 8-byte aligned in memory");
  }
  out.words = {reinterpret_cast<const std::uint64_t*>(words),
               h.layout.pir_word_count};
  return out;
}

}  // namespace

ParsedIndex ReadIndex(std::span<const std::uint8_t> bytes) {
  const Header h = ReadHeader(bytes);
  return {.clusters = ReadClusters(bytes, h),
          .buckets = ReadBuckets(bytes, h),
          .dims = h.d,
          .vectors_offset = h.layout.vectors,
          .ids = {reinterpret_cast<const std::uint32_t*>(bytes.data() +
                                                         h.layout.ids),
                  h.n},
          .pir = ReadPirSection(bytes, h)};
}

}  // namespace caracal::server::index
