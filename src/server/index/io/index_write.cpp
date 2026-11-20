#include "src/server/index/io/index_write.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <utility>
#include <vector>

#include "src/common/io/bytes.hpp"
#include "src/common/io/write_io.hpp"
#include "src/common/pir/pir_params.hpp"
#include "src/server/index/io/index_format.hpp"
#include "src/server/index/pir_database.hpp"

namespace caracal::server::index {

void WriteIndex(const std::filesystem::path& path,
                std::span<const Cluster> clusters,
                const std::optional<ListBuckets>& buckets, const Corpus& corpus,
                const common::quant::Quantizer& quantizer) {
  using format::U32;
  using format::U64;
  const std::size_t nc = clusters.size();
  const std::size_t n = corpus.size();
  const std::size_t d = corpus.dims();
  format::CheckPartition(clusters, n, d);
  if (buckets.has_value() && buckets->layout().num_lists() != nc) {
    throw std::invalid_argument(
        "WriteIndex: the bucket assignment is for another list count");
  }
  const std::size_t num_buckets = buckets.has_value()
                                      ? buckets->layout().num_buckets()
                                      : format::kCuckooBuckets;
  constexpr std::size_t kMax = std::numeric_limits<U32>::max();
  if (nc > kMax || n > kMax || d > kMax) {
    throw std::length_error("WriteIndex: NC, N or D exceeds uint32");
  }

  const std::optional<common::pir::PirParams> pir_params =
      PirParamsFor(clusters, corpus);
  std::optional<PirEncoder> encoder;
  std::vector<U64> moduli;
  format::PirShape pir;
  if (pir_params.has_value()) {
    encoder.emplace();
    moduli = encoder->moduli();
    pir = {.element_coeffs = pir_params->element_coeffs,
           .poly_degree = common::pir::kPirPolyDegree,
           .num_moduli = moduli.size()};
  }
  const format::Layout layout =
      format::ComputeLayout(nc, n, d, num_buckets, pir);

  common::io::ByteWriter writer(layout.pir_words);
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
  writer.Put(static_cast<U32>(num_buckets));
  if (buckets.has_value()) {
    writer.PutAll(buckets->bucket_of());
  }
  writer.Put(static_cast<U32>(pir.element_coeffs));
  writer.Put(static_cast<U32>(pir.poly_degree));
  writer.Put(static_cast<U32>(pir.num_moduli));
  if (!moduli.empty()) {
    writer.PutAll(std::span<const U64>(moduli));
  }
  const std::vector<std::uint8_t> head = std::move(writer).Take();
  common::io::WriteIO out(path);
  out.Write(head);

  if (encoder.has_value()) {
    const std::size_t points = PaddedListSize(clusters);
    std::vector<std::uint32_t> values(pir.element_coeffs);
    std::vector<U64> words(common::pir::NumSlices(*pir_params) *
                           encoder->slice_words());
    for (const Cluster& cluster : clusters) {
      PackList(cluster, corpus, quantizer, points, values);
      encoder->Encode(values, words);
      out.Write({reinterpret_cast<const std::uint8_t*>(words.data()),
                 words.size() * sizeof(U64)});
    }
  }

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
