// SPDX-License-Identifier: Apache-2.0
// Element layout follows OpenPanther's PirData (experimental/panther/
// protocol/common.cc); written independently, not adapted.
#include "src/snapshot/pir_layout.hpp"

#include <algorithm>
#include <stdexcept>

#include "src/utils/quantize.hpp"

namespace caracal::snapshot {

namespace {

constexpr std::uint64_t kThreeBytes = std::uint64_t{1} << 24;

// Writes `value` as `bytes` bytes, most significant first.
void PutBytes(std::uint64_t value, std::size_t bytes, std::uint32_t* out) {
  for (std::size_t b = 0; b < bytes; ++b) {
    out[b] =
        static_cast<std::uint32_t>((value >> (8 * (bytes - 1 - b))) & 0xFF);
  }
}

std::uint32_t GetBytes(const std::uint32_t* in, std::size_t bytes) {
  std::uint32_t value = 0;
  for (std::size_t b = 0; b < bytes; ++b) {
    value = (value << 8) | in[b];
  }
  return value;
}

}  // namespace

PirLayout MakePirLayout(const ivf::IvfIndex& index) {
  if (index.num_vectors() >= kPirPaddingId) {
    throw std::invalid_argument("PirLayout: vector IDs do not fit in 3 bytes");
  }
  if (utils::MaxQuantizedDistance(index.dims()) >= kThreeBytes) {
    throw std::invalid_argument(
        "PirLayout: squared norms do not fit in 3 bytes");
  }
  PirLayout layout{.dims = index.dims()};
  for (std::size_t l = 0; l < index.num_lists(); ++l) {
    layout.points_per_list =
        std::max(layout.points_per_list, index.list_size(l));
  }
  return layout;
}

namespace {

// Writes list `l` into `out` (element_values() values, zero-initialized).
void PackInto(const ivf::IvfIndex& index, const PirLayout& layout,
              std::size_t l, std::uint32_t* out) {
  const std::size_t d = layout.dims;
  const std::size_t pv = layout.point_values();
  const auto members = index.list(l);
  for (std::size_t i = 0; i < layout.points_per_list; ++i) {
    std::uint32_t* point = out + i * pv;
    if (i < members.size()) {
      const data::VectorId id = members[i];
      const std::vector<std::uint32_t> q =
          utils::Quantize8(index.vectors().row(id));
      std::copy(q.begin(), q.end(), point);
      PutBytes(id, kPirIdBytes, point + d);
      PutBytes(utils::SquaredNorm(q), kPirNormBytes, point + d + kPirIdBytes);
    } else {
      // Coordinates stay 0.
      PutBytes(kPirPaddingId, kPirIdBytes, point + d);
      PutBytes(utils::MaxQuantizedDistance(d), kPirNormBytes,
               point + d + kPirIdBytes);
    }
  }
}

}  // namespace

std::vector<std::uint32_t> PackList(const ivf::IvfIndex& index,
                                    const PirLayout& layout,
                                    std::size_t list_id) {
  std::vector<std::uint32_t> out(layout.element_values());
  PackInto(index, layout, list_id,
           out.data());  // index.list throws if out of range
  return out;
}

std::vector<std::uint32_t> PackLists(const ivf::IvfIndex& index,
                                     const PirLayout& layout) {
  const std::size_t ev = layout.element_values();
  std::vector<std::uint32_t> out(index.num_lists() * ev);
  for (std::size_t l = 0; l < index.num_lists(); ++l) {
    PackInto(index, layout, l, out.data() + l * ev);
  }
  return out;
}

PirPoint UnpackPoint(const PirLayout& layout,
                     std::span<const std::uint32_t> element,
                     std::size_t point) {
  if (element.size() != layout.element_values()) {
    throw std::invalid_argument("UnpackPoint: element has the wrong size");
  }
  if (point >= layout.points_per_list) {
    throw std::out_of_range("UnpackPoint: point out of range");
  }
  const std::uint32_t* p = element.data() + point * layout.point_values();
  if (std::any_of(p, p + layout.point_values(),
                  [](std::uint32_t v) { return v > 0xFF; })) {
    throw std::invalid_argument("UnpackPoint: value does not fit in a byte");
  }
  PirPoint out;
  out.coords.assign(p, p + layout.dims);
  out.id = GetBytes(p + layout.dims, kPirIdBytes);
  out.norm = GetBytes(p + layout.dims + kPirIdBytes, kPirNormBytes);
  return out;
}

}  // namespace caracal::snapshot
