#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/data/cluster.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/snapshot/index_handle.hpp"
#include "src/snapshot/pir_layout.hpp"
#include "src/snapshot/snapshot.hpp"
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
  // fewer vectors. Throws std::invalid_argument if query.size() != dims() or
  // k is 0.
  [[nodiscard]] std::vector<data::VectorId> Search(
      std::span<const std::float32_t> query, std::size_t k) const;

  // API 2: the vectors with the given IDs, in the same order, copied out of
  // the mapped file. Throws std::out_of_range if an ID is >= num_vectors().
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const data::VectorId> ids) const;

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
  // key `he` holds. Throws std::invalid_argument if
  // enc_query.size() != dims().
  [[nodiscard]] snapshot::EncryptedCentroidDistances CentroidDistanceShares(
      const snapshot::Snapshot& snapshot, const utils::HeServer& he,
      std::span<const seal::Ciphertext> enc_query) const;

  // Public PIR parameters of SelectSingle; the client builds its PirClient
  // from pir_params() and reads the shares with pir_layout(). Throw
  // std::invalid_argument if the index does not fit the PIR layout.
  [[nodiscard]] snapshot::PirLayout pir_layout() const {
    return handle_.pir_layout();
  }
  [[nodiscard]] pir::PirParams pir_params() const {
    return handle_.pir_params();
  }

  // Private step 3 (Panther step 5, one list at a time), server side. The
  // client sends only `selector`, its encoded (compressed) request for the
  // list with some shuffled label s. The server passes it to `pir` (this
  // session's PIR server, holding the client's keys), which decodes it into
  // the full selector and answers over every list, with the labels of
  // `snapshot` translated to real lists. `snapshot` must be this query's
  // (from NewSnapshot), so s means the same list as in the earlier steps.
  // Returns the reply for the client (its share of list s, laid out as
  // pir_layout()) and the server's share. The first call builds the PIR
  // database. Throws std::invalid_argument if `pir` was not made with
  // pir_params() or the selector is malformed.
  [[nodiscard]] pir::Answer SelectSingle(
      const pir::PirServer& pir, const snapshot::Snapshot& snapshot,
      const pir::EncodedSelector& selector) const;

  [[nodiscard]] std::size_t dims() const noexcept { return shape_.dims; }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return shape_.num_vectors;
  }
  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shape_.num_lists;
  }
  [[nodiscard]] std::size_t nprobe() const noexcept { return nprobe_; }

  // True if the vectors are served from the memory-mapped file.
  [[nodiscard]] bool vectors_mapped() const noexcept {
    return shape_.vectors_mapped;
  }

 private:
  QueryService(snapshot::IndexHandle handle, std::size_t nprobe);

  snapshot::IndexHandle handle_;
  // The index's shape, read once from a snapshot at construction.
  struct Shape {
    std::size_t dims;
    std::size_t num_vectors;
    std::size_t num_lists;
    bool vectors_mapped;
  };
  static Shape ShapeOf(const snapshot::IndexHandle& handle);

  Shape shape_;
  std::size_t nprobe_;
};

}  // namespace caracal::api
