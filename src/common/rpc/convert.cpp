#include "src/common/grpc/convert.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace caracal::common::grpc {

namespace {

using common::protocol::BeginQueryRequest;
using common::protocol::BeginQueryResponse;
using common::protocol::CentroidDistancesRequest;
using common::protocol::CentroidDistancesResponse;
using common::protocol::DatabaseInfo;
using common::protocol::EndQueryRequest;
using common::protocol::EndQueryResponse;
using common::protocol::ErrorResponse;
using common::protocol::FetchListsRequest;
using common::protocol::FetchListsResponse;
using common::protocol::GetVectorsRequest;
using common::protocol::GetVectorsResponse;
using common::protocol::GoodbyeRequest;
using common::protocol::GoodbyeResponse;
using common::protocol::HelloRequest;
using common::protocol::HelloResponse;
using common::protocol::InfoRequest;
using common::protocol::NearestPointsRequest;
using common::protocol::NearestPointsResponse;
using common::protocol::Request;
using common::protocol::Response;
using common::protocol::SearchRequest;
using common::protocol::SearchResponse;
using common::protocol::SelectClustersRequest;
using common::protocol::SelectClustersResponse;
using common::protocol::ShutdownRequest;
using common::protocol::ShutdownResponse;

using Bytes = std::vector<std::uint8_t>;
using ProtoBytes = google::protobuf::RepeatedPtrField<std::string>;

std::string ToString(const Bytes& bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

Bytes ToBytes(const std::string& bytes) { return {bytes.begin(), bytes.end()}; }

void AddAll(const std::vector<Bytes>& from, ProtoBytes& to) {
  to.Reserve(static_cast<int>(from.size()));
  for (const Bytes& bytes : from) {
    to.Add(ToString(bytes));
  }
}

std::vector<Bytes> ToBytesList(const ProtoBytes& from) {
  std::vector<Bytes> out;
  out.reserve(from.size());
  for (const std::string& bytes : from) {
    out.push_back(ToBytes(bytes));
  }
  return out;
}

void AddAll(const std::vector<std::vector<Bytes>>& from,
            google::protobuf::RepeatedPtrField<pb::Ciphertexts>& to) {
  to.Reserve(static_cast<int>(from.size()));
  for (const std::vector<Bytes>& parts : from) {
    AddAll(parts, *to.Add()->mutable_parts());
  }
}

std::vector<std::vector<Bytes>> ToBytesList(
    const google::protobuf::RepeatedPtrField<pb::Ciphertexts>& from) {
  std::vector<std::vector<Bytes>> out;
  out.reserve(from.size());
  for (const pb::Ciphertexts& parts : from) {
    out.push_back(ToBytesList(parts.parts()));
  }
  return out;
}

[[noreturn]] void NotServed(const char* what) {
  throw std::invalid_argument(std::string(what) + " is not served over gRPC");
}

void Encode(const InfoRequest&, pb::Request& out) { (void)out.mutable_info(); }

void Encode(const SearchRequest&, pb::Request&) { NotServed("Search"); }

void Encode(const GetVectorsRequest&, pb::Request&) { NotServed("GetVectors"); }

void Encode(const ShutdownRequest&, pb::Request&) { NotServed("Shutdown"); }

void Encode(const HelloRequest& r, pb::Request& out) {
  pb::HelloRequest& m = *out.mutable_hello();
  m.set_poly_degree(r.poly_degree);
  m.set_plain_bits(r.plain_bits);
  m.set_public_key(ToString(r.public_key));
  AddAll(r.pir_public_keys, *m.mutable_pir_public_keys());
  AddAll(r.pir_galois_keys, *m.mutable_pir_galois_keys());
}

void Encode(const GoodbyeRequest&, pb::Request& out) {
  (void)out.mutable_goodbye();
}

void Encode(const BeginQueryRequest&, pb::Request& out) {
  (void)out.mutable_begin_query();
}

void Encode(const EndQueryRequest&, pb::Request& out) {
  (void)out.mutable_end_query();
}

void Encode(const CentroidDistancesRequest& r, pb::Request& out) {
  AddAll(r.encrypted_query,
         *out.mutable_centroid_distances()->mutable_encrypted_query());
}

void Encode(const SelectClustersRequest& r, pb::Request& out) {
  pb::SelectClustersRequest& m = *out.mutable_select_clusters();
  m.set_nprobe(r.nprobe);
  m.set_num_bins(r.num_bins);
}

void Encode(const FetchListsRequest& r, pb::Request& out) {
  AddAll(r.selectors, *out.mutable_fetch_lists()->mutable_selectors());
}

void Encode(const NearestPointsRequest& r, pb::Request& out) {
  out.mutable_nearest_points()->set_k(r.k);
}

void Encode(const DatabaseInfo& r, pb::Response& out) {
  pb::DatabaseInfo& m = *out.mutable_info();
  m.set_dims(r.dims);
  m.set_num_vectors(r.num_vectors);
  m.set_num_lists(r.num_lists);
  m.set_nprobe(r.nprobe);
  m.set_pir_element_size(r.pir_element_size);
}

void Encode(const SearchResponse&, pb::Response&) { NotServed("Search"); }

void Encode(const GetVectorsResponse&, pb::Response&) {
  NotServed("GetVectors");
}

void Encode(const ShutdownResponse&, pb::Response&) { NotServed("Shutdown"); }

void Encode(const HelloResponse&, pb::Response& out) {
  (void)out.mutable_hello();
}

void Encode(const GoodbyeResponse&, pb::Response& out) {
  (void)out.mutable_goodbye();
}

void Encode(const BeginQueryResponse&, pb::Response& out) {
  (void)out.mutable_begin_query();
}

void Encode(const EndQueryResponse&, pb::Response& out) {
  (void)out.mutable_end_query();
}

void Encode(const CentroidDistancesResponse& r, pb::Response& out) {
  pb::CentroidDistancesResponse& m = *out.mutable_centroid_distances();
  AddAll(r.ciphertexts, *m.mutable_ciphertexts());
  m.mutable_labels()->Add(r.labels.begin(), r.labels.end());
}

void Encode(const SelectClustersResponse& r, pb::Response& out) {
  out.mutable_select_clusters()->set_rows(r.rows);
}

void Encode(const FetchListsResponse& r, pb::Response& out) {
  AddAll(r.replies, *out.mutable_fetch_lists()->mutable_replies());
}

void Encode(const NearestPointsResponse& r, pb::Response& out) {
  pb::NearestPointsResponse& m = *out.mutable_nearest_points();
  AddAll(r.ciphertexts, *m.mutable_ciphertexts());
  m.set_points(r.points);
}

void Encode(const ErrorResponse& r, pb::Response& out) {
  out.mutable_error()->set_message(r.message);
}

}  // namespace

void ToProto(const Request& request, pb::Request& out) {
  out.Clear();
  std::visit([&out](const auto& r) { Encode(r, out); }, request);
}

void ToProto(const Response& response, pb::Response& out) {
  out.Clear();
  std::visit([&out](const auto& r) { Encode(r, out); }, response);
}

Request FromProto(const pb::Request& request) {
  switch (request.kind_case()) {
    case pb::Request::kInfo:
      return InfoRequest{};
    case pb::Request::kHello: {
      const pb::HelloRequest& m = request.hello();
      return HelloRequest{.poly_degree = m.poly_degree(),
                          .plain_bits = m.plain_bits(),
                          .public_key = ToBytes(m.public_key()),
                          .pir_public_keys = ToBytesList(m.pir_public_keys()),
                          .pir_galois_keys = ToBytesList(m.pir_galois_keys())};
    }
    case pb::Request::kGoodbye:
      return GoodbyeRequest{};
    case pb::Request::kBeginQuery:
      return BeginQueryRequest{};
    case pb::Request::kEndQuery:
      return EndQueryRequest{};
    case pb::Request::kCentroidDistances:
      return CentroidDistancesRequest{
          ToBytesList(request.centroid_distances().encrypted_query())};
    case pb::Request::kSelectClusters:
      return SelectClustersRequest{
          .nprobe = request.select_clusters().nprobe(),
          .num_bins = request.select_clusters().num_bins()};
    case pb::Request::kFetchLists:
      return FetchListsRequest{ToBytesList(request.fetch_lists().selectors())};
    case pb::Request::kNearestPoints:
      return NearestPointsRequest{request.nearest_points().k()};
    case pb::Request::KIND_NOT_SET:
      break;
  }
  throw std::invalid_argument("empty request");
}

Response FromProto(const pb::Response& response) {
  switch (response.kind_case()) {
    case pb::Response::kInfo: {
      const pb::DatabaseInfo& m = response.info();
      return DatabaseInfo{.dims = m.dims(),
                          .num_vectors = m.num_vectors(),
                          .num_lists = m.num_lists(),
                          .nprobe = m.nprobe(),
                          .pir_element_size = m.pir_element_size()};
    }
    case pb::Response::kHello:
      return HelloResponse{};
    case pb::Response::kGoodbye:
      return GoodbyeResponse{};
    case pb::Response::kBeginQuery:
      return BeginQueryResponse{};
    case pb::Response::kEndQuery:
      return EndQueryResponse{};
    case pb::Response::kCentroidDistances: {
      const pb::CentroidDistancesResponse& m = response.centroid_distances();
      return CentroidDistancesResponse{
          .ciphertexts = ToBytesList(m.ciphertexts()),
          .labels = {m.labels().begin(), m.labels().end()}};
    }
    case pb::Response::kSelectClusters:
      return SelectClustersResponse{response.select_clusters().rows()};
    case pb::Response::kFetchLists:
      return FetchListsResponse{ToBytesList(response.fetch_lists().replies())};
    case pb::Response::kNearestPoints:
      return NearestPointsResponse{
          .ciphertexts = ToBytesList(response.nearest_points().ciphertexts()),
          .points = response.nearest_points().points()};
    case pb::Response::kError:
      return ErrorResponse{response.error().message()};
    case pb::Response::KIND_NOT_SET:
      break;
  }
  throw std::invalid_argument("empty response");
}

}  // namespace caracal::common::grpc
