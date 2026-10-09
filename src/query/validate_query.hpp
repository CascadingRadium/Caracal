#pragma once

#include <cstddef>
#include <span>
#include <stdfloat>

#include "seal/seal.h"

namespace caracal::query {

// The public shape of an index: what a query is validated against.
struct IndexShape {
  std::size_t dims = 0;
  std::size_t num_vectors = 0;
  std::size_t num_lists = 0;
};

// The one place a query is checked. Each Validate* function below throws
// std::invalid_argument on a bad request and otherwise returns a token that
// only that function can make. Everything downstream (Index, Snapshot, the
// private steps) takes the token and does not check again, so a function that
// takes one can rely on the checks having passed.
//
// A Query and a EncryptedQuery borrow the caller's data,
// which must outlive them.

// A plaintext query: `vector` has dims() entries, 1 <= nprobe <= num_lists,
// k >= 1.
class Query {
 public:
  [[nodiscard]] std::span<const std::float32_t> vector() const noexcept {
    return vector_;
  }
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }
  [[nodiscard]] std::size_t k() const noexcept { return k_; }

 private:
  friend Query ValidateQuery(const IndexShape&,
                                      std::span<const std::float32_t>,
                                      std::size_t, std::size_t);
  Query(std::span<const std::float32_t> vector, std::size_t nprobe,
                 std::size_t k) noexcept
      : vector_(vector), nprobe_(nprobe), k_(k) {}

  std::span<const std::float32_t> vector_;
  std::size_t nprobe_;
  std::size_t k_;
};

[[nodiscard]] Query ValidateQuery(
    const IndexShape& shape, std::span<const std::float32_t> query,
    std::size_t nprobe, std::size_t k);

// A private query: one ciphertext per dimension, and quantized distances
// small enough for the secure comparison under a plaintext modulus of
// 2^plain_bits (every distance must stay below 2^(plain_bits-1) - 1).
class EncryptedQuery {
 public:
  [[nodiscard]] std::span<const seal::Ciphertext> ciphertexts()
      const noexcept {
    return ciphertexts_;
  }

 private:
  friend EncryptedQuery ValidateEncryptedQuery(
      const IndexShape&, std::span<const seal::Ciphertext>, std::size_t);
  explicit EncryptedQuery(
      std::span<const seal::Ciphertext> ciphertexts) noexcept
      : ciphertexts_(ciphertexts) {}

  std::span<const seal::Ciphertext> ciphertexts_;
};

[[nodiscard]] EncryptedQuery ValidateEncryptedQuery(
    const IndexShape& shape, std::span<const seal::Ciphertext> enc_query,
    std::size_t plain_bits);

// The client's cluster selection over `rows` secret-shared distances:
// 1 <= nprobe <= num_bins <= rows.
class Selection {
 public:
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }
  [[nodiscard]] std::size_t num_bins() const noexcept { return num_bins_; }

 private:
  friend Selection ValidateSelection(std::size_t, std::size_t,
                                              std::size_t);
  Selection(std::size_t nprobe, std::size_t num_bins) noexcept
      : nprobe_(nprobe), num_bins_(num_bins) {}

  std::size_t nprobe_;
  std::size_t num_bins_;
};

[[nodiscard]] Selection ValidateSelection(std::size_t rows,
                                                   std::size_t nprobe,
                                                   std::size_t num_bins);

}  // namespace caracal::query
