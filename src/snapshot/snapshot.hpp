#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/data/cluster.hpp"
#include "src/ivf/ivf_index.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/utils/he_server.hpp"

namespace caracal::snapshot {

// The centroids in 8-bit quantized form, for homomorphic arithmetic. Built
// once by the index handle and shared by every snapshot.
struct QuantizedCentroids {
  std::size_t dims = 0;
  std::vector<std::uint32_t> values;  // row-major, real list ID order
  std::vector<std::uint64_t> norms;   // ||c||^2 of each quantized centroid
};

// Server-side output of Panther's step 2 for one snapshot: the centroid
// distances, secret-shared between client and server. Row s is the list with
// shuffled ID s.
struct EncryptedCentroidDistances {
  // To send to the client. Decrypting them gives the client's share of each
  // row's inner product <q, c> in coefficient s % N of ciphertext s / N.
  std::vector<seal::Ciphertext> for_client;
  // Shuffled list ID of each row; sent to the client as is.
  std::vector<std::uint32_t> labels;
  // The server's share of each row's squared distance, mod t. Stays on the
  // server.
  std::vector<std::uint32_t> server_shares;
};

// A per-query view of a shared Index in which the list (cluster) IDs are
// randomly permuted, following Panther's per-query cluster shuffle.
//
// Every list ID a Snapshot takes or returns is a *shuffled* ID in
// 0 .. num_lists()-1. The snapshot translates it to the real list ID before
// touching the index, so the real IDs never leave this class (except through
// real_list_id(), which is for server-side use and tests). Vector IDs are not
// shuffled.
//
// Snapshots are made by IndexHandle::NewSnapshot(), each with a fresh
// uniformly random permutation. A snapshot shares ownership of the index, so
// it stays usable even after its index handle is gone. It is immutable, so it can
// be read from several threads; copying it copies only the permutation.
class Snapshot {
 public:
  // Normally made by IndexHandle::NewSnapshot(). `shuffled_to_real[s]` is the
  // real list ID behind shuffled ID s. Throws std::invalid_argument if
  // `index` or `quantized` is null, or `shuffled_to_real` is not a
  // permutation of 0 .. index->num_lists()-1.
  Snapshot(std::shared_ptr<const index::Index> index,
           std::shared_ptr<const QuantizedCentroids> quantized,
           std::vector<std::uint32_t> shuffled_to_real);

  [[nodiscard]] std::size_t num_lists() const noexcept {
    return shuffled_to_real_.size();
  }
  [[nodiscard]] std::size_t dims() const noexcept { return index_->dims(); }
  [[nodiscard]] std::size_t num_vectors() const noexcept {
    return index_->num_vectors();
  }

  // True if the index's vectors are read in place from a memory-mapped file.
  [[nodiscard]] bool vectors_mapped() const noexcept {
    return index_->vectors().borrowed();
  }

  // The real list ID behind shuffled ID `shuffled_id`. Throws
  // std::out_of_range if shuffled_id >= num_lists().
  [[nodiscard]] std::size_t real_list_id(std::size_t shuffled_id) const;

  // Reverse mapping: the shuffled ID of real list `real_id`. Throws
  // std::out_of_range if real_id >= num_lists().
  [[nodiscard]] std::size_t shuffled_list_id(std::size_t real_id) const;

  // Panther's step 2 in plaintext: takes the index's (real list ID, distance)
  // payload and relabels it through the reverse mapping. Row s holds shuffled
  // ID s and its distance. Throws std::invalid_argument if
  // query.size() != dims().
  [[nodiscard]] std::vector<index::CentroidDistance> centroid_distances(
      std::span<const std::float32_t> query) const;

  // Panther's step 2 under HE, server side. `enc_query[j]` encrypts the
  // client's 8-bit quantized q_j as a constant polynomial, under the key
  // `he` holds. The centroids are packed in shuffled order, so row s of the
  // result is the list with shuffled ID s and the row order tells the client
  // nothing about real IDs. Computes Enc(<q, c>) for every list, splits it
  // into shares with H2A, and turns the server's share into a distance share
  // (||c||^2 - 2 * share mod t, as in OpenPanther). Throws
  // std::invalid_argument if enc_query.size() != dims() or the quantized
  // distances could reach t.
  [[nodiscard]] EncryptedCentroidDistances encrypted_centroid_distances(
      const utils::HeServer& he,
      std::span<const seal::Ciphertext> enc_query) const;

  // Panther's step 5 for one list, server side (PIR -> secret shares). The
  // client asked, through `selector`, for the list with some shuffled ID s,
  // without revealing s. `pir` expands the selector and answers over `db`
  // (every list, in real ID order) with grid cell s mapped to real list
  // real_list_id(s): this snapshot's shuffle, applied by indexing, at no
  // cost. The client's share of list s goes in Answer::for_client; the
  // server keeps Answer::server_shares. Throws std::invalid_argument if
  // `pir` or `db` was not made for num_lists() lists, or the selector is
  // malformed.
  [[nodiscard]] pir::Answer pir_select_single(
      const pir::PirServer& pir, const pir::PirDatabase& db,
      const pir::EncodedSelector& selector) const;

  // Centroid / vector IDs / size of the list with shuffled ID `shuffled_id`.
  // Throw std::out_of_range if shuffled_id >= num_lists().
  [[nodiscard]] std::span<const std::float32_t> centroid(
      std::size_t shuffled_id) const;
  [[nodiscard]] std::span<const data::VectorId> list(
      std::size_t shuffled_id) const;
  [[nodiscard]] std::size_t list_size(std::size_t shuffled_id) const;

  // Shuffled IDs of the `nprobe` lists whose centroids are nearest to
  // `query`, nearest first (ties broken by lower shuffled ID). Throws
  // std::invalid_argument if query.size() != dims() or nprobe is 0 or greater
  // than num_lists().
  [[nodiscard]] std::vector<std::size_t> probe(
      std::span<const std::float32_t> query, std::size_t nprobe) const;

  // IVF-Flat search through the shuffle: probe() picks shuffled list IDs,
  // they are translated to real IDs, and the index scans those lists.
  // Returns the `k` nearest vectors, nearest first. The result does not
  // depend on the permutation. Throws std::invalid_argument if
  // query.size() != dims(), k is 0, or nprobe is out of range.
  [[nodiscard]] std::vector<index::Neighbor> search(
      std::span<const std::float32_t> query, std::size_t nprobe,
      std::size_t k) const;

  // Vector `id` (row `id` of the index's vectors). Throws std::out_of_range
  // if id >= num_vectors().
  [[nodiscard]] std::span<const std::float32_t> vector(data::VectorId id) const;

 private:
  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::vector<std::uint32_t> shuffled_to_real_;  // [shuffled ID] -> real ID
  std::vector<std::uint32_t> real_to_shuffled_;  // [real ID] -> shuffled ID
};

}  // namespace caracal::snapshot
