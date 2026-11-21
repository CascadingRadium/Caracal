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
#include "src/server/index/io/index_read.hpp"

namespace caracal::server::index {

Index::Index(const std::filesystem::path& path)
    : quantizer_(common::quant::MakeQuantizer()), file_(path) {
  ParsedIndex parsed = ReadIndex(file_.bytes());
  clusters_ = std::move(parsed.clusters);
  buckets_ = std::move(parsed.buckets);
  dims_ = parsed.dims;
  num_vectors_ = parsed.num_vectors;
  const PirSection& section = parsed.pir;
  if (section.element_coeffs == 0) {
    return;
  }
  if (section.poly_degree != common::pir::kPirPolyDegree ||
      section.moduli != PirEncoder().moduli()) {
    throw std::invalid_argument(
        "Index: PIR database built for other PIR parameters; rebuild the "
        "index");
  }
  if (section.element_coeffs % common::pir::PackedPointValues(dims_) != 0) {
    throw std::invalid_argument(
        "Index: PIR database lists are not a whole number of points");
  }
  pir_.emplace(common::pir::PirParams{.num_elements = clusters_.size(),
                                      .element_coeffs = section.element_coeffs},
               section.words);
  std::vector<std::uint32_t> values(section.element_coeffs);
  PackPadding(dims_, values);
  pir_padding_.emplace(
      common::pir::PirParams{.num_elements = 1,
                             .element_coeffs = section.element_coeffs},
      std::span<const std::uint32_t>(values));
}

const Cluster& Index::at(std::size_t list_id) const {
  if (list_id >= clusters_.size()) {
    throw std::out_of_range("Index: list ID out of range");
  }
  return clusters_[list_id];
}

std::span<const std::float32_t> Index::centroid(std::size_t list_id) const {
  return at(list_id).centroid();
}

}  // namespace caracal::server::index
