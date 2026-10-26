#include "src/server/index/index.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/common/io/read_io.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/pir/pir_params.hpp"
#include "src/common/util/distance.hpp"
#include "src/server/index/io/index_read.hpp"

namespace caracal::server::index {

namespace {

Corpus OpenCorpus(const std::filesystem::path& path,
                  const common::quant::Quantizer& quantizer,
                  std::vector<Cluster>& clusters,
                  std::optional<PirDatabase>& pir,
                  std::optional<PirDatabase>& pir_padding) {
  common::io::ReadIO file(path, common::io::ReadMode::kMap);
  ParsedIndex parsed = ReadIndex(file.bytes());
  clusters = std::move(parsed.clusters);
  const PirSection& section = parsed.pir;
  if (section.element_coeffs != 0) {
    if (section.poly_degree != common::pir::kPirPolyDegree ||
        section.moduli != PirEncoder().moduli()) {
      throw std::invalid_argument(
          "Index: PIR database built for other PIR parameters; rebuild the "
          "index");
    }
    pir.emplace(
        common::pir::PirParams{.num_elements = clusters.size(),
                               .element_coeffs = section.element_coeffs},
        section.words);
  }
  const std::size_t dims = parsed.dims;
  Corpus corpus(std::move(file), dims, parsed.vectors_offset, parsed.ids);
  if (pir.has_value()) {
    const std::size_t point_values = common::pir::PackedPointValues(dims);
    if (section.element_coeffs % point_values != 0) {
      throw std::invalid_argument(
          "Index: PIR database lists are not a whole number of points");
    }
    const std::size_t points = section.element_coeffs / point_values;
    std::vector<std::uint32_t> values(section.element_coeffs);
    PackList(Cluster(std::vector<std::float32_t>(dims), {}), corpus, quantizer,
             points, values);
    pir_padding.emplace(
        common::pir::PirParams{.num_elements = 1,
                               .element_coeffs = section.element_coeffs},
        std::span<const std::uint32_t>(values));
  }
  return corpus;
}

}  // namespace

Index::Index(const std::filesystem::path& path)
    : quantizer_(common::quant::MakeQuantizer()),
      corpus_(OpenCorpus(path, *quantizer_, clusters_, pir_, pir_padding_)) {}

const Cluster& Index::at(std::size_t list_id) const {
  if (list_id >= clusters_.size()) {
    throw std::out_of_range("Index: list ID out of range");
  }
  return clusters_[list_id];
}

std::span<const std::float32_t> Index::centroid(std::size_t list_id) const {
  return at(list_id).centroid();
}

std::vector<std::float32_t> Index::centroid_distances(
    const query::Query& query) const {
  std::vector<std::float32_t> out(clusters_.size());
  for (std::size_t j = 0; j < clusters_.size(); ++j) {
    out[j] = common::util::L2Squared(query.vector(), clusters_[j].centroid());
  }
  return out;
}

std::vector<Neighbor> Index::search_lists(
    const query::Query& query, std::span<const std::size_t> list_ids) const {
  std::vector<Neighbor> candidates;
  for (const std::size_t list_id : list_ids) {
    for (const std::uint32_t id : at(list_id).members()) {
      candidates.push_back(
          {id, common::util::L2Squared(corpus_.vector(id), query.vector())});
    }
  }

  const std::size_t keep = std::min(query.k(), candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + keep,
                    candidates.end(), [](const Neighbor& a, const Neighbor& b) {
                      return a.distance != b.distance ? a.distance < b.distance
                                                      : a.id < b.id;
                    });
  candidates.resize(keep);
  return candidates;
}

}  // namespace caracal::server::index
