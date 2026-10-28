#pragma once

#include <cstddef>
#include <span>

#include "seal/seal.h"

namespace caracal::server::query {

struct IndexShape {
  std::size_t dims = 0;
  std::size_t num_vectors = 0;
  std::size_t num_lists = 0;
};

class EncryptedQuery {
 public:
  [[nodiscard]] std::span<const seal::Ciphertext> ciphertexts() const noexcept {
    return ciphertexts_;
  }

 private:
  explicit EncryptedQuery(
      std::span<const seal::Ciphertext> ciphertexts) noexcept
      : ciphertexts_(ciphertexts) {}

  friend EncryptedQuery ValidateEncryptedQuery(
      const IndexShape&, std::span<const seal::Ciphertext>, std::size_t);
  std::span<const seal::Ciphertext> ciphertexts_;
};

[[nodiscard]] EncryptedQuery ValidateEncryptedQuery(
    const IndexShape& shape, std::span<const seal::Ciphertext> enc_query,
    std::size_t plain_bits);

class Selection {
 public:
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }
  [[nodiscard]] std::size_t num_bins() const noexcept { return num_bins_; }

 private:
  Selection(std::size_t nprobe, std::size_t num_bins) noexcept
      : nprobe_(nprobe), num_bins_(num_bins) {}

  friend Selection ValidateSelection(std::size_t, std::size_t, std::size_t);
  std::size_t nprobe_;
  std::size_t num_bins_;
};

[[nodiscard]] Selection ValidateSelection(std::size_t rows, std::size_t nprobe,
                                          std::size_t num_bins);

}  // namespace caracal::server::query
