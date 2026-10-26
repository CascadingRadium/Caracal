#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "seal/seal.h"
#include "src/common/pir/pir_params.hpp"
#include "src/common/quant/quantizer.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/index/corpus.hpp"

namespace caracal::server::index {

[[nodiscard]] std::size_t PaddedListSize(std::span<const Cluster> clusters);

[[nodiscard]] std::optional<common::pir::PirParams> PirParamsFor(
    std::span<const Cluster> clusters, const Corpus& corpus);

void PackList(const Cluster& cluster, const Corpus& corpus,
              const common::quant::Quantizer& quantizer, std::size_t points,
              std::span<std::uint32_t> out);

[[nodiscard]] std::vector<std::uint32_t> PackLists(
    std::span<const Cluster> clusters, const Corpus& corpus,
    const common::quant::Quantizer& quantizer);

class PirEncoder {
 public:
  PirEncoder();

  [[nodiscard]] std::size_t slice_words() const;
  [[nodiscard]] std::vector<std::uint64_t> moduli() const;
  void Encode(std::span<const std::uint32_t> values,
              std::span<std::uint64_t> out) const;

 private:
  seal::SEALContext context_;
  seal::Evaluator evaluator_;
};

class PirDatabase {
 public:
  PirDatabase(common::pir::PirParams params,
              std::span<const std::uint32_t> elements);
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
  [[nodiscard]] std::span<const std::uint64_t> slice(std::size_t element,
                                                     std::size_t slice) const {
    return words_.subspan((element * num_slices_ + slice) * slice_words_,
                          slice_words_);
  }

 private:
  common::pir::PirParams params_;
  std::size_t num_slices_;
  std::size_t slice_words_;
  std::vector<std::uint64_t> owned_;
  std::span<const std::uint64_t> words_;
};

}  // namespace caracal::server::index
