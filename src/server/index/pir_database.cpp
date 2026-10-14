#include "src/server/index/pir_database.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "src/common/he/bfv.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/util/quantize.hpp"

namespace caracal::server::index {

namespace {

using common::pir::GridShape;
using common::pir::kIdBytes;
using common::pir::kNormBytes;
using common::pir::kNormLimit;
using common::pir::kPaddingId;
using common::pir::kPirPlainModulus;
using common::pir::kPirPolyDegree;
using common::pir::NumSlices;
using common::pir::PackedPointValues;
using common::pir::PadValue;
using common::pir::PirParams;
using common::util::MaxQuantizedDistance;

// Writes the low `bytes` bytes of `value`, most significant first, one padded
// byte per value.
void PutBytes(std::uint64_t value, std::size_t bytes, std::uint32_t* out) {
  for (std::size_t b = 0; b < bytes; ++b) {
    out[b] = PadValue(
        static_cast<std::uint32_t>((value >> (8 * (bytes - 1 - b))) & 0xFF));
  }
}

}  // namespace

bool FitsPackLayout(std::size_t num_vectors, std::size_t dims) {
  return num_vectors < kPaddingId && MaxQuantizedDistance(dims) < kNormLimit;
}

std::size_t PaddedListSize(std::span<const Cluster> clusters) {
  std::size_t points = 0;
  for (const Cluster& cluster : clusters) {
    points = std::max(points, cluster.size());
  }
  return points;
}

std::optional<PirParams> PirParamsFor(std::span<const Cluster> clusters,
                                      const Corpus& corpus) {
  if (!FitsPackLayout(corpus.size(), corpus.dims())) {
    return std::nullopt;
  }
  const std::size_t points = PaddedListSize(clusters);
  const std::size_t point_values = PackedPointValues(corpus.dims());
  if (points == 0 ||
      points > std::numeric_limits<std::uint32_t>::max() / point_values) {
    return std::nullopt;
  }
  const PirParams params{.num_elements = clusters.size(),
                         .element_coeffs = points * point_values};
  try {
    (void)GridShape(params);
  } catch (const std::invalid_argument&) {
    return std::nullopt;
  }
  return params;
}

void PackList(const Cluster& cluster, const Corpus& corpus, std::size_t points,
              std::span<std::uint32_t> out) {
  const std::size_t d = corpus.dims();
  const std::size_t point_values = PackedPointValues(d);
  if (cluster.size() > points || out.size() != points * point_values) {
    throw std::invalid_argument(
        "PackList: out must hold `points` points, at least the list's size");
  }
  const auto members = cluster.members();
  std::uint32_t* point = out.data();
  for (std::size_t i = 0; i < points; ++i, point += point_values) {
    if (i < members.size()) {
      const std::vector<std::uint32_t> q =
          common::util::Quantize8(corpus.vector(members[i]));
      std::ranges::transform(q, point, PadValue);
      PutBytes(members[i], kIdBytes, point + d);
      PutBytes(common::util::SquaredNorm(q), kNormBytes, point + d + kIdBytes);
    } else {
      std::fill_n(point, d, PadValue(0));
      PutBytes(kPaddingId, kIdBytes, point + d);
      PutBytes(MaxQuantizedDistance(d), kNormBytes, point + d + kIdBytes);
    }
  }
}

std::vector<std::uint32_t> PackLists(std::span<const Cluster> clusters,
                                     const Corpus& corpus) {
  const std::size_t d = corpus.dims();
  if (corpus.size() >= kPaddingId) {
    throw std::invalid_argument("PackLists: vector IDs do not fit in 3 bytes");
  }
  if (MaxQuantizedDistance(d) >= kNormLimit) {
    throw std::invalid_argument(
        "PackLists: squared norms do not fit in 3 bytes");
  }
  const std::size_t points = PaddedListSize(clusters);
  const std::size_t element = points * PackedPointValues(d);
  std::vector<std::uint32_t> out(clusters.size() * element);
  for (std::size_t l = 0; l < clusters.size(); ++l) {
    PackList(clusters[l], corpus, points,
             std::span(out).subspan(l * element, element));
  }
  return out;
}

// ---- PirEncoder

PirEncoder::PirEncoder()
    : context_(common::he::MakeBfvContext(common::pir::PirHeParams()[0])),
      evaluator_(context_) {}

std::size_t PirEncoder::slice_words() const {
  return kPirPolyDegree *
         context_.first_context_data()->parms().coeff_modulus().size();
}

std::vector<std::uint64_t> PirEncoder::moduli() const {
  std::vector<std::uint64_t> out;
  for (const seal::Modulus& q :
       context_.first_context_data()->parms().coeff_modulus()) {
    out.push_back(q.value());
  }
  return out;
}

void PirEncoder::Encode(std::span<const std::uint32_t> values,
                        std::span<std::uint64_t> out) const {
  const std::size_t n = kPirPolyDegree;
  const std::size_t words = slice_words();
  const std::size_t slices = (values.size() + n - 1) / n;
  if (values.empty() || out.size() != slices * words) {
    throw std::invalid_argument(
        "PirEncoder: out must hold ceil(values / N) slices");
  }
  for (std::size_t s = 0; s < slices; ++s) {
    const std::size_t first = s * n;
    const std::size_t count = std::min(n, values.size() - first);
    seal::Plaintext pt(n);  // unused tail stays 0
    for (std::size_t i = 0; i < count; ++i) {
      if (values[first + i] >= kPirPlainModulus) {
        throw std::invalid_argument("PirEncoder: value >= 2^12");
      }
      pt[i] = values[first + i];
    }
    const std::span<std::uint64_t> slice = out.subspan(s * words, words);
    if (pt.is_zero()) {
      std::ranges::fill(slice, 0);  // the NTT of zero
      continue;
    }
    evaluator_.transform_to_ntt_inplace(pt, context_.first_parms_id());
    std::copy_n(pt.data(), words, slice.begin());
  }
}

// ---- PirDatabase

PirDatabase::PirDatabase(PirParams params,
                         std::span<const std::uint32_t> elements)
    : params_(params), num_slices_(NumSlices(params)), slice_words_(0) {
  (void)GridShape(params);  // validates
  const std::size_t len = params.element_coeffs;
  if (elements.size() != params.num_elements * len) {
    throw std::invalid_argument(
        "PirDatabase: elements must be num_elements x element_coeffs");
  }
  const PirEncoder encoder;
  slice_words_ = encoder.slice_words();
  const std::size_t element_words = num_slices_ * slice_words_;
  owned_.resize(params.num_elements * element_words);
  for (std::size_t e = 0; e < params.num_elements; ++e) {
    encoder.Encode(elements.subspan(e * len, len),
                   std::span(owned_).subspan(e * element_words, element_words));
  }
  words_ = owned_;
}

PirDatabase::PirDatabase(PirParams params, std::span<const std::uint64_t> words)
    : params_(params),
      num_slices_(NumSlices(params)),
      slice_words_(PirEncoder().slice_words()),
      words_(words) {
  (void)GridShape(params);  // validates
  if (words.size() != params.num_elements * num_slices_ * slice_words_) {
    throw std::invalid_argument(
        "PirDatabase: word count does not match the parameters");
  }
}

}  // namespace caracal::server::index
