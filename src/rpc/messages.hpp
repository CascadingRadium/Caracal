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
//
// The private protocol runs inside a session, and each query inside it:
//
//   Info                     any time; gives the public parameters
//   Hello {keys}             opens the session (keys registered once)
//     BeginQuery             new snapshot: a fresh shuffle of the list IDs
//       CentroidDistances    at most once per query
//       SelectClusters       after CentroidDistances
//       SelectSingle         after SelectClusters, at most nprobe times
//     EndQuery               the snapshot and all query state are destroyed
//     BeginQuery ... EndQuery
//   Goodbye                  drops the keys and any open query
//   Shutdown                 stops the server, any time
//
// A request out of this order is answered with an ErrorResponse and changes
// nothing. Search and GetVectors are the plaintext (INSECURE-POC) APIs and
// need no session.
namespace caracal::rpc {

// ---- Requests (client -> server)

// Asks for the database's shape.
struct InfoRequest {};

// API 1: IDs of the k nearest vectors to `query`.
// INSECURE-POC: sends the query to the server in the clear; the private path
// (Hello, then a query of private steps) replaces it.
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

// Opens a session. Carries the client's keys, so the server can compute on
// its ciphertexts: the BFV public key for distances (and the parameters it
// was made with), and for PIR the public key and Galois keys of each of the
// two layers (made for the grid in DatabaseInfo, see pir::PirHeParams).
// Reveals: only public keys and parameters.
struct HelloRequest {
  std::size_t poly_degree = 0;
  std::size_t plain_bits = 0;
  std::vector<std::uint8_t> public_key;
  std::vector<std::vector<std::uint8_t>> pir_public_keys;  // [layer]
  std::vector<std::vector<std::uint8_t>> pir_galois_keys;  // [layer]
};

// Closes the session: the server drops the keys and any open query.
// Reveals: nothing.
struct GoodbyeRequest {};

// Starts a query: the server takes a new snapshot, a fresh random shuffle of
// the list IDs, used by every step until EndQuery.
// Reveals: that a query starts.
struct BeginQueryRequest {};

// Ends the query: the server destroys its snapshot and every share it kept.
// Reveals: that the query ended.
struct EndQueryRequest {};

// Private step 1 (Panther step 2): the query, 8-bit quantized, one BFV
// ciphertext per dimension (q_j as a constant polynomial), serialized.
// Reveals to the server: nothing beyond the dimension (BFV is semantically
// secure).
struct CentroidDistancesRequest {
  std::vector<std::vector<std::uint8_t>> encrypted_query;
};

// Private step 2 (Panther steps 3-4) on the open query: ApproxTopK over
// the secret-shared centroid distances (num_bins bins, then down to nprobe),
// run jointly over the MPC link; the winners' labels are then revealed to the
// client only. The server answers before the joint computation starts.
// Reveals to the server: nprobe and num_bins (public parameters).
struct SelectClustersRequest {
  std::size_t nprobe = 0;
  std::size_t num_bins = 0;
};

// Private step 3 (Panther step 5, one list at a time) on the open query: the
// PIR-encoded request for the list with one of the selected shuffled labels
// (pir::EncodedSelector, two serialized ciphertexts). The server answers
// over every list and keeps its share of the chosen one.
// Reveals to the server: nothing (semantically secure, and its work is the
// same whichever label is asked for).
struct SelectSingleRequest {
  std::vector<std::vector<std::uint8_t>> selector;
};

using Request =
    std::variant<InfoRequest, SearchRequest, GetVectorsRequest, ShutdownRequest,
                 HelloRequest, GoodbyeRequest, BeginQueryRequest,
                 EndQueryRequest, CentroidDistancesRequest,
                 SelectClustersRequest, SelectSingleRequest>;

// ---- Responses (server -> client)

// Answer to InfoRequest.
struct DatabaseInfo {
  std::size_t dims = 0;
  std::size_t num_vectors = 0;
  std::size_t num_lists = 0;
  std::size_t nprobe = 0;
  // PIR: points per padded list (the longest list's length), which with
  // dims fixes the PIR element layout (snapshot::PirLayout). 0 if the index
  // does not fit the layout; then Hello is refused.
  std::size_t pir_points_per_list = 0;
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

// Answers to the session and query lifecycle requests.
struct HelloResponse {};
struct GoodbyeResponse {};
struct BeginQueryResponse {};
struct EndQueryResponse {};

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

// Answer to SelectSingleRequest: the PIR reply (pir::Reply, serialized
// ciphertexts). Decrypted, it is the client's share of the chosen list; the
// server keeps the other share.
// Reveals to the client: only its share, the list minus a fresh random mask.
struct SelectSingleResponse {
  std::vector<std::vector<std::uint8_t>> reply;
};

using Response = std::variant<DatabaseInfo, SearchResponse, GetVectorsResponse,
                              ShutdownResponse, HelloResponse, GoodbyeResponse,
                              BeginQueryResponse, EndQueryResponse,
                              CentroidDistancesResponse, SelectClustersResponse,
                              SelectSingleResponse, ErrorResponse>;

}  // namespace caracal::rpc
