// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "src/data/cluster.hpp"
#include "seal/seal.h"
#include "src/snapshot/snapshot.hpp"
#include "src/snapshot/snapshot_factory.hpp"
#include "src/utils/he_server.hpp"

namespace caracal::api {

struct QueryServiceOptions {
  // Lists scanned per query. Values above the index's list count are lowered
  // to it; 0 is rejected.
  std::size_t nprobe = 8;
  // Tests only: makes the per-query cluster shuffles reproducible. Leave
  // unset in real use.
  std::optional<std::uint64_t> shuffle_seed = std::nullopt;
};

// Result of the first private step: the snapshot the query runs against
// (its shuffle must be reused by later steps) and the secret-shared centroid
// distance table.
struct CentroidShareStep {
  snapshot::Snapshot snapshot;
  snapshot::EncryptedCentroidDistances table;
};

// The query layer over a serialized IVF index on disk.
//
// The service owns a SnapshotFactory, which owns the index; it never touches
// the index directly. Every request runs against its own Snapshot, so every
// query sees a fresh random permutation of the cluster IDs (Panther's
// per-query shuffle).
//
// Open() memory-maps the index file. The metadata (centroids, list sizes,
// vector IDs) is copied into memory; the vectors are read straight from the
// mapping, so they are paged in from disk only as queries touch them.
//
// The service is immutable after Open(), so Search() and GetVectors() are
// safe to call from several threads at once. Move-only.
class QueryService {
 public:
  // Maps and loads the index file written by IvfIndex::serialize(). Throws
  // std::runtime_error if the file cannot be mapped, std::invalid_argument if
  // it is not a valid index or options.nprobe is 0.
  [[nodiscard]] static QueryService Open(const std::filesystem::path& path,
                                         QueryServiceOptions options = {});

  QueryService(const QueryService&) = delete;
  QueryService& operator=(const QueryService&) = delete;
  QueryService(QueryService&&) noexcept = default;
  QueryService& operator=(QueryService&&) noexcept = default;
  ~QueryService() = default;

  // API 1: IDs of the k nearest vectors to `query` by squared Euclidean
  // distance, nearest first. Searches the nprobe() nearest lists only, so the
  // result is approximate, and holds fewer than k IDs if those lists hold
  // fewer vectors. Throws std::invalid_argument if query.size() != dims() or
  // k is 0.
  [[nodiscard]] std::vector<data::VectorId> Search(
      std::span<const std::float32_t> query, std::size_t k) const;

  // API 2: the vectors with the given IDs, in the same order, copied out of
  // the mapped file. Throws std::out_of_range if an ID is >= num_vectors().
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const data::VectorId> ids) const;

  // Private step 1 (Panther step 2), server side: takes a new snapshot, then
  // computes the encrypted centroid distances in its shuffled order and
  // secret-shares them (see Snapshot::encrypted_centroid_distances).
  // `enc_query` encrypts the client's 8-bit quantized query, one ciphertext
  // per dimension, under the key `he` holds. Throws std::invalid_argument if
  // enc_query.size() != dims().
  [[nodiscard]] CentroidShareStep CentroidDistanceShares(
      const utils::HeServer& he,
      std::span<const seal::Ciphertext> enc_query) const;

  [[nodiscard]] std::size_t dims() const noexcept { return factory_.dims(); }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return factory_.num_vectors();
  }
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return factory_.num_lists();
  }
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }

  // True if the vectors are served from the memory-mapped file.
  [[nodiscard]] bool vectors_mapped() const noexcept {
    return factory_.vectors_mapped();
  }

 private:
  QueryService(snapshot::SnapshotFactory factory, std::size_t nprobe);

  snapshot::SnapshotFactory factory_;
  std::size_t nprobe_;
};

}  // namespace caracal::api
