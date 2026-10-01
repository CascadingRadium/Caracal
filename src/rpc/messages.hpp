// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <stdfloat>
#include <string>
#include <variant>
#include <vector>

#include "src/data/cluster.hpp"

// The messages a Client and a Server exchange over a Channel. Every request
// gets exactly one response.
namespace caracal::rpc {

// ---- Requests (client -> server)

// Asks for the database's shape.
struct InfoRequest {};

// API 1: IDs of the k nearest vectors to `query`.
// INSECURE-POC: sends the query to the server in the clear; the private path
// (RegisterHeKey + CentroidDistances, then later steps) replaces it.
struct SearchRequest {
  std::vector<std::float32_t> query;
  std::size_t k = 0;
};

// API 2: the vectors with these IDs.
// INSECURE-POC: the server sees which IDs the client wants.
struct GetVectorsRequest {
  std::vector<data::VectorId> ids;
};

// Asks the server to stop after acknowledging.
struct ShutdownRequest {};

// Gives the server the client's BFV public key (and the parameters it was
// made with), so it can compute on the client's ciphertexts. Once per session.
// Reveals: only the public key and parameters, both public.
struct RegisterHeKeyRequest {
  std::size_t poly_degree = 0;
  std::size_t plain_bits = 0;
  std::vector<std::uint8_t> public_key;
};

// Private step 1 (Panther step 2): the query, 8-bit quantized, one BFV
// ciphertext per dimension (q_j as a constant polynomial), serialized.
// Reveals to the server: nothing beyond the dimension (BFV is semantically
// secure).
struct CentroidDistancesRequest {
  std::vector<std::vector<std::uint8_t>> encrypted_query;
};

// Private step 2 (Panther steps 3-4) on the pending query: ApproxTopK over
// the secret-shared centroid distances (num_bins bins, then down to nprobe),
// run jointly over the MPC link; the winners' labels are then revealed to the
// client only. The server answers before the joint computation starts.
// Reveals to the server: nprobe and num_bins (public parameters).
struct SelectClustersRequest {
  std::size_t nprobe = 0;
  std::size_t num_bins = 0;
};

using Request =
    std::variant<InfoRequest, SearchRequest, GetVectorsRequest, ShutdownRequest,
                 RegisterHeKeyRequest, CentroidDistancesRequest,
                 SelectClustersRequest>;

// ---- Responses (server -> client)

// Answer to InfoRequest.
struct DatabaseInfo {
  std::size_t dims = 0;
  std::size_t num_vectors = 0;
  std::size_t num_lists = 0;
  std::size_t nprobe = 0;
};

// Answer to SearchRequest: IDs only, nearest first.
struct SearchResponse {
  std::vector<data::VectorId> ids;
};

// Answer to GetVectorsRequest: vectors in the order the IDs were given.
struct GetVectorsResponse {
  std::vector<std::vector<std::float32_t>> vectors;
};

// Answer to ShutdownRequest.
struct ShutdownResponse {};

// Answer to RegisterHeKeyRequest.
struct RegisterHeKeyResponse {};

// Answer to CentroidDistancesRequest: the client's half of a secret-shared
// table with one row per list. Row s has label `labels[s]` (a shuffled list
// ID) and its inner-product share in coefficient s % N of ciphertext s / N.
// The server keeps the other half.
// Reveals to the client: the shuffled labels (a fresh random permutation per
// query, so they say nothing about real list IDs) and its shares, which are
// masked by the server's random H2A masks.
struct CentroidDistancesResponse {
  std::vector<std::vector<std::uint8_t>> ciphertexts;
  std::vector<std::uint32_t> labels;
};

// Sent instead of the normal answer when a request fails (for example a query
// of the wrong dimension).
struct ErrorResponse {
  std::string message;
};

// Answer to SelectClustersRequest: the server accepts and is about to run its
// half of the joint computation over `rows` rows.
struct SelectClustersResponse {
  std::size_t rows = 0;
};

using Response =
    std::variant<DatabaseInfo, SearchResponse, GetVectorsResponse,
                 ShutdownResponse, RegisterHeKeyResponse,
                 CentroidDistancesResponse, SelectClustersResponse,
                 ErrorResponse>;

}  // namespace caracal::rpc
