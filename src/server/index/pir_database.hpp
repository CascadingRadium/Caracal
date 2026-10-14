#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/common/pir/pir_params.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"

// The IVF lists in PIR form, the database of Panther step 5: every list
// packed into PIR values (layout in src/common/pir/pack_layout.hpp), then
// encoded as layer-0 plaintexts in NTT form (src/common/pir/pir_params.hpp).
// The index build writes it into the index file
// (src/server/index/io/index_format.hpp) and the server reads it straight
// from the file's mapping.
namespace caracal::server::index {

// Whether points of this many `dims`-dimensional vectors fit the packed
// layout: IDs below kPaddingId and squared quantized norms below kNormLimit
// (3 bytes each).
[[nodiscard]] bool FitsPackLayout(std::size_t num_vectors, std::size_t dims);

// Points per packed list: every list is padded to the longest one.
[[nodiscard]] std::size_t PaddedListSize(std::span<const Cluster> clusters);

// The PIR parameters of these lists (one element per list, in list order),
// or nullopt if they do not fit the PIR layout (FitsPackLayout, element size
// within uint32, a valid grid). Without them the server answers plaintext
// searches only.
[[nodiscard]] std::optional<common::pir::PirParams> PirParamsFor(
    std::span<const Cluster> clusters, const Corpus& corpus);

// Packs `cluster` into `out` as one PIR element of `points` points, each
// common::pir::PackedPointValues(dims) values: its members first (8-bit
// quantized coordinates, 3-byte ID, 3-byte squared norm), then padding
// points (zero coordinates, kPaddingId, the largest possible norm). Every
// byte is stored as common::pir::PadValue(byte). The caller checks
// FitsPackLayout. Throws std::invalid_argument if the cluster has more than
// `points` members or out.size() is not points * PackedPointValues(dims).
void PackList(const Cluster& cluster, const Corpus& corpus, std::size_t points,
              std::span<std::uint32_t> out);

// Every list packed by PackList, in list order, PaddedListSize(clusters)
// points each. Throws std::invalid_argument unless FitsPackLayout.
[[nodiscard]] std::vector<std::uint32_t> PackLists(
    std::span<const Cluster> clusters, const Corpus& corpus);

// Encodes PIR elements as layer-0 plaintexts in NTT form. Each slice of N
// values becomes N * L words (L = layer 0's primes at its first level, the
// level fresh ciphertexts are at): exactly the data of a seal::Plaintext
// after Evaluator::transform_to_ntt_inplace.
class PirEncoder {
 public:
  PirEncoder();

  // Words per slice, N * L.
  [[nodiscard]] std::size_t slice_words() const;
  // Layer 0's first-level primes, which the words are reduced by.
  [[nodiscard]] std::vector<std::uint64_t> moduli() const;

  // Encodes one element of values.size() values, each < 2^12, into `out`,
  // ceil(values.size() / N) slices. Throws std::invalid_argument if `values`
  // is empty, a value is >= 2^12 or out.size() does not match.
  void Encode(std::span<const std::uint32_t> values,
              std::span<std::uint64_t> out) const;

 private:
  seal::SEALContext context_;
  seal::Evaluator evaluator_;
};

// The PIR database: num_elements elements of NumSlices(params) slices, each
// slice slice_words() words (see PirEncoder), element after element. It
// either owns its words or views words kept elsewhere (the index file's
// mapping, which must outlive it). Immutable, so safe to read from several
// threads.
class PirDatabase {
 public:
  // Encodes `elements` (row-major, num_elements x element_coeffs) into words
  // it owns. Throws std::invalid_argument if the size does not match, a
  // value is >= 2^12, or the parameters are invalid (see GridShape).
  PirDatabase(common::pir::PirParams params,
              std::span<const std::uint32_t> elements);

  // Views already encoded words. Throws std::invalid_argument if the
  // parameters are invalid or the word count does not match them.
  PirDatabase(common::pir::PirParams params,
              std::span<const std::uint64_t> words);

  PirDatabase(const PirDatabase&) = delete;
  PirDatabase& operator=(const PirDatabase&) = delete;
  PirDatabase(PirDatabase&&) noexcept = default;
  PirDatabase& operator=(PirDatabase&&) noexcept = default;
  ~PirDatabase() = default;

  [[nodiscard]] const common::pir::PirParams& params() const noexcept {
    return params_;
  }
  [[nodiscard]] std::size_t slice_words() const noexcept {
    return slice_words_;
  }
  // Slice `slice` of element `element`.
  [[nodiscard]] std::span<const std::uint64_t> slice(std::size_t element,
                                                     std::size_t slice) const {
    return words_.subspan((element * num_slices_ + slice) * slice_words_,
                          slice_words_);
  }
  // Every word, element after element.
  [[nodiscard]] std::span<const std::uint64_t> words() const noexcept {
    return words_;
  }

 private:
  common::pir::PirParams params_;
  std::size_t num_slices_;
  std::size_t slice_words_;
  std::vector<std::uint64_t> owned_;  // empty for a view
  std::span<const std::uint64_t> words_;
};

}  // namespace caracal::server::index
