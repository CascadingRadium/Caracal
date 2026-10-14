#pragma once

#include <cstddef>
#include <cstdint>
#include <stdfloat>
#include <string>
#include <variant>
#include <vector>

namespace caracal::common::protocol {

struct InfoRequest {};

struct SearchRequest {
  std::vector<std::float32_t> query;
  std::size_t k = 0;
};

struct GetVectorsRequest {
  std::vector<std::uint32_t> ids;
};

struct ShutdownRequest {};

struct HelloRequest {
  std::size_t poly_degree = 0;
  std::size_t plain_bits = 0;
  std::vector<std::uint8_t> public_key;
  std::vector<std::vector<std::uint8_t>> pir_public_keys;  // [layer]
  std::vector<std::vector<std::uint8_t>> pir_galois_keys;  // [layer]
};

struct GoodbyeRequest {};

struct BeginQueryRequest {};
struct EndQueryRequest {};
struct CentroidDistancesRequest {
  std::vector<std::vector<std::uint8_t>> encrypted_query;
};

struct SelectClustersRequest {
  std::size_t nprobe = 0;
  std::size_t num_bins = 0;
};
struct SelectSingleRequest {
  std::vector<std::vector<std::uint8_t>> selector;
};

using Request =
    std::variant<InfoRequest, SearchRequest, GetVectorsRequest, ShutdownRequest,
                 HelloRequest, GoodbyeRequest, BeginQueryRequest,
                 EndQueryRequest, CentroidDistancesRequest,
                 SelectClustersRequest, SelectSingleRequest>;

struct DatabaseInfo {
  std::size_t dims = 0;
  std::size_t num_vectors = 0;
  std::size_t num_lists = 0;
  std::size_t nprobe = 0;
  std::size_t pir_element_size = 0;
};

struct SearchResponse {
  std::vector<std::uint32_t> ids;
};

struct GetVectorsResponse {
  std::vector<std::vector<std::float32_t>> vectors;
};

struct ShutdownResponse {};
struct HelloResponse {};
struct GoodbyeResponse {};
struct BeginQueryResponse {};
struct EndQueryResponse {};

struct CentroidDistancesResponse {
  std::vector<std::vector<std::uint8_t>> ciphertexts;
  std::vector<std::uint32_t> labels;
};

struct ErrorResponse {
  std::string message;
};

struct SelectClustersResponse {
  std::size_t rows = 0;
};

struct SelectSingleResponse {
  std::vector<std::vector<std::uint8_t>> reply;
};

using Response = std::variant<DatabaseInfo, SearchResponse, GetVectorsResponse,
                              ShutdownResponse, HelloResponse, GoodbyeResponse,
                              BeginQueryResponse, EndQueryResponse,
                              CentroidDistancesResponse, SelectClustersResponse,
                              SelectSingleResponse, ErrorResponse>;

}  // namespace caracal::common::protocol
