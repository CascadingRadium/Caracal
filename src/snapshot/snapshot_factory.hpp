// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>

#include "src/ivf/ivf_index.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/snapshot/pir_layout.hpp"
#include "src/snapshot/snapshot.hpp"

namespace caracal::snapshot {

struct SnapshotFactoryOptions {
  // Tests only: makes the sequence of shuffles reproducible. Leave unset in
  // real use, so every shuffle draws fresh randomness from std::random_device
  // (the CPU's hardware generator or /dev/urandom on Linux).
  std::optional<std::uint64_t> seed = std::nullopt;
};

// Owns the one IvfIndex (behind a shared_ptr) and hands out Snapshots of it,
// each with its own random list-ID permutation. Intended use: one snapshot per
// query.
//
// NewSnapshot() is thread-safe. Move-only.
class SnapshotFactory {
 public:
  // Memory-maps the index file written by IvfIndex::serialize(): metadata is
  // copied, vectors are read in place (see IvfIndex::FromMapped). Throws
  // std::runtime_error if the file cannot be mapped, std::invalid_argument if
  // it is not a valid index.
  [[nodiscard]] static SnapshotFactory Open(
      const std::filesystem::path& path, SnapshotFactoryOptions options = {});

  // Takes ownership of an in-memory index. Throws std::length_error if it has
  // more lists than a uint32 can number.
  explicit SnapshotFactory(ivf::IvfIndex index,
                           SnapshotFactoryOptions options = {});

  SnapshotFactory(SnapshotFactory&&) noexcept = default;
  SnapshotFactory& operator=(SnapshotFactory&&) noexcept = default;

  // A snapshot sharing this factory's index, with a fresh uniformly random
  // permutation of the list IDs.
  [[nodiscard]] Snapshot NewSnapshot() const;

  [[nodiscard]] std::size_t dims() const noexcept { return index_->dims(); }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return index_->num_vectors();
  }
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return index_->num_lists();
  }
  // True if the vectors are served from a memory-mapped file.
  [[nodiscard]] bool vectors_mapped() const noexcept {
    return index_->vectors().borrowed();
  }

  // PIR view of the index (Panther step 5): one element per list, laid out
  // as pir_layout() describes. Both are public parameters. Throw
  // std::invalid_argument if the index does not fit the layout (see
  // MakePirLayout).
  [[nodiscard]] PirLayout pir_layout() const;
  [[nodiscard]] pir::PirParams pir_params() const;

  // Every list packed as a PIR database, in real list ID order. Built on the
  // first call (it is large: about 64 KiB per 4,096 values of every list)
  // and shared by every later call; thread-safe. Throws like pir_layout(),
  // and then retries on the next call.
  [[nodiscard]] const pir::PirDatabase& pir_database() const;

 private:
  // Lazily built PIR database, behind a pointer so the factory stays
  // movable.
  struct PirStore {
    std::once_flag once;
    std::optional<pir::PirDatabase> db;
  };

  // Generator for the seeded (test) mode, shared by all calls.
  struct SeededRng {
    explicit SeededRng(std::uint64_t seed) : rng(seed) {}
    std::mutex mu;
    std::mt19937_64 rng;
  };

  std::shared_ptr<const ivf::IvfIndex> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::unique_ptr<SeededRng> seeded_;  // null unless options.seed was set
  std::shared_ptr<PirStore> pir_ = std::make_shared<PirStore>();
};

}  // namespace caracal::snapshot
