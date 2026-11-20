#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "src/common/pir/buckets.hpp"

namespace caracal::common::protocol {

struct InfoRequest {};

struct HelloRequest {
  std::size_t poly_degree = 0;
  std::size_t plain_bits = 0;
  std::vector<std::uint8_t> public_key;
  std::vector<std::vector<std::uint8_t>> pir_public_keys;
  std::vector<std::vector<std::uint8_t>> pir_galois_keys;
};

struct BeginQueryRequest {};
struct EndQueryRequest {};
struct CentroidDistancesRequest {
  std::vector<std::vector<std::uint8_t>> encrypted_query;
};

struct SelectClustersRequest {
  std::size_t nprobe = 0;
  std::size_t num_bins = 0;
};
struct FetchListsRequest {
  std::vector<std::vector<std::vector<std::uint8_t>>> selectors;
};

struct NearestPointsRequest {
  std::size_t k = 0;
};

using Request =
    std::variant<InfoRequest, HelloRequest, BeginQueryRequest, EndQueryRequest,
                 CentroidDistancesRequest, SelectClustersRequest,
                 FetchListsRequest, NearestPointsRequest>;

struct DatabaseInfo {
  std::size_t dims = 0;
  std::size_t num_vectors = 0;
  std::size_t num_lists = 0;
  std::size_t num_buckets = 0;
  std::size_t nprobe = 0;
  std::size_t pir_element_size = 0;
  common::pir::LayoutKind layout = common::pir::LayoutKind::kColoring;
};

struct HelloResponse {};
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

struct FetchListsResponse {
  std::vector<std::vector<std::vector<std::uint8_t>>> replies;
};

struct NearestPointsResponse {
  std::vector<std::vector<std::uint8_t>> ciphertexts;
  std::size_t points = 0;
};

using Response = std::variant<DatabaseInfo, HelloResponse, BeginQueryResponse,
                              EndQueryResponse, CentroidDistancesResponse,
                              SelectClustersResponse, FetchListsResponse,
                              NearestPointsResponse, ErrorResponse>;

}  // namespace caracal::common::protocol
