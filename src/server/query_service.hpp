#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/server/he_server.hpp"
#include "src/server/index/cluster.hpp"
#include "src/server/pir_server.hpp"
#include "src/server/query/query.hpp"
#include "src/server/snapshot/index_handle.hpp"
#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server {

// The default lists scanned per query for an index of num_vectors vectors:
// round(num_vectors^(1/4)), at least 1.
[[nodiscard]] std::size_t DefaultNprobe(std::size_t num_vectors);

struct QueryServiceOptions {
  // Lists scanned per query; unset means DefaultNprobe(num_vectors). Values
  // above the index's list count are lowered to it; 0 is rejected.
  std::optional<std::size_t> nprobe = std::nullopt;
  // Tests only: makes the per-query cluster shuffles reproducible. Leave
  // unset in real use.
  std::optional<std::uint64_t> shuffle_seed = std::nullopt;
};

// The query layer over a serialized IVF index on disk.
//
// The service owns an IndexHandle, which owns the index; it never touches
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
  // Maps and loads the index file written by Index::serialize(). Throws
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
  // fewer vectors. Validates the request once (query::ValidateQuery); throws
  // std::invalid_argument if query.size() != dims() or k is 0.
  [[nodiscard]] std::vector<std::uint32_t> Search(
      std::span<const std::float32_t> query, std::size_t k) const;

  // API 2: the vectors with the given IDs, in the same order, copied out of
  // the mapped file. Throws std::out_of_range if an ID is >= num_vectors().
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const std::uint32_t> ids) const;

  // Starts a private query: a snapshot with a fresh random shuffle of the
  // list IDs. Every private step of that query must use this same snapshot,
  // so a shuffled label means the same list throughout; the next query gets
  // a new one.
  [[nodiscard]] snapshot::Snapshot NewSnapshot() const {
    return handle_.NewSnapshot();
  }

  // Private step 1 (Panther step 2), server side: computes the encrypted
  // centroid distances in `snapshot`'s shuffled order and secret-shares them
  // (see Snapshot::encrypted_centroid_distances). `enc_query` encrypts the
  // client's 8-bit quantized query, one ciphertext per dimension, under the
  // key `he` holds. Validates the request once
  // (query::ValidateEncryptedQuery); throws std::invalid_argument if
  // enc_query.size() != dims() or the distances are too large for the
  // plaintext modulus of `he`.
  [[nodiscard]] snapshot::EncryptedCentroidDistances CentroidDistanceShares(
      const snapshot::Snapshot& snapshot, const HeServer& he,
      std::span<const seal::Ciphertext> enc_query) const;

  // Public PIR parameters of SelectSingle; the client builds its PirClient
  // from them. An element is one list as Snapshot::pack_lists lays it out.
  // Throws std::invalid_argument if the index does not fit that layout.
  [[nodiscard]] common::pir::PirParams pir_params() const;

  // Private step 3 (Panther step 5, one list at a time), server side. The
  // client sends only `selector`, its encoded (compressed) request for the
  // list with some shuffled label s. The server passes it to `pir` (this
  // session's PIR server, holding the client's keys), which decodes it into
  // the full selector and answers over every list, with the labels of
  // `snapshot` translated to real lists. `snapshot` must be this query's
  // (from NewSnapshot), so s means the same list as in the earlier steps.
  // Returns the reply for the client (its share of list s, laid out as
  // Snapshot::pack_lists) and the server's share. Throws
  // std::invalid_argument if `pir` was not made with pir_params() or the
  // selector is malformed.
  [[nodiscard]] Answer SelectSingle(
      const PirServer& pir, const snapshot::Snapshot& snapshot,
      const common::pir::EncodedSelector& selector) const;

  // Private step 3 for every selected list at once: SelectSingle on each of
  // `selectors`, up to `parallelism` at a time (a worker pool, see
  // common::util::ParallelFor; at most this machine's hardware threads).
  // Returns the answers in selector order. Throws as SelectSingle, and
  // std::invalid_argument if parallelism is 0.
  [[nodiscard]] std::vector<Answer> FetchLists(
      const PirServer& pir, const snapshot::Snapshot& snapshot,
      std::span<const common::pir::EncodedSelector> selectors,
      std::size_t parallelism) const;

  [[nodiscard]] std::size_t dims() const noexcept { return shape_.dims; }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return shape_.num_vectors;
  }
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shape_.num_lists;
  }
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }

 private:
  QueryService(snapshot::IndexHandle handle, std::optional<std::size_t> nprobe);

  snapshot::IndexHandle handle_;
  // Read once at construction from a snapshot whose shuffle is never used.
  query::IndexShape shape_;
  std::size_t nprobe_;
  // Built at construction from the packed lists; both empty if the index
  // does not fit the layout.
  std::optional<common::pir::PirParams> pir_params_;
  std::shared_ptr<const PirDatabase> pir_db_;
};

}  // namespace caracal::server
