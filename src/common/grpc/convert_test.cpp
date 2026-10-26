#include "src/common/grpc/convert.hpp"

#include <cstdint>
#include <stdexcept>
#include <variant>
#include <vector>

#include "src/common/protocol/messages.hpp"
#include "src/testing/check.hpp"

namespace {

using namespace caracal;
using namespace caracal::common::protocol;

template <typename T>
T RoundTrip(const Request& request) {
  common::grpc::pb::Request proto;
  common::grpc::ToProto(request, proto);
  common::grpc::pb::Request parsed;
  EXPECT(parsed.ParseFromString(proto.SerializeAsString()));
  return std::get<T>(common::grpc::FromProto(parsed));
}

template <typename T>
T RoundTrip(const Response& response) {
  common::grpc::pb::Response proto;
  common::grpc::ToProto(response, proto);
  common::grpc::pb::Response parsed;
  EXPECT(parsed.ParseFromString(proto.SerializeAsString()));
  return std::get<T>(common::grpc::FromProto(parsed));
}

void TestRequests() {
  const HelloRequest hello{.poly_degree = 2048,
                           .plain_bits = 24,
                           .public_key = {0, 1, 255},
                           .pir_public_keys = {{7}, {}},
                           .pir_galois_keys = {{1, 2}, {3}}};
  const auto h = RoundTrip<HelloRequest>(hello);
  EXPECT(h.poly_degree == 2048 && h.plain_bits == 24);
  EXPECT(h.public_key == hello.public_key);
  EXPECT(h.pir_public_keys == hello.pir_public_keys);
  EXPECT(h.pir_galois_keys == hello.pir_galois_keys);

  const auto c = RoundTrip<CentroidDistancesRequest>(
      CentroidDistancesRequest{{{9, 8}, {}, {0}}});
  EXPECT((c.encrypted_query ==
          std::vector<std::vector<std::uint8_t>>{{9, 8}, {}, {0}}));

  const auto s = RoundTrip<SelectClustersRequest>(
      SelectClustersRequest{.nprobe = 183, .num_bins = 1830});
  EXPECT(s.nprobe == 183 && s.num_bins == 1830);

  const FetchListsRequest fetch{{{{1}, {2, 3}}, {}, {{}}}};
  EXPECT(RoundTrip<FetchListsRequest>(fetch).selectors == fetch.selectors);
  EXPECT(RoundTrip<NearestPointsRequest>(NearestPointsRequest{10}).k == 10);
  (void)RoundTrip<InfoRequest>(InfoRequest{});
  (void)RoundTrip<GoodbyeRequest>(GoodbyeRequest{});
  (void)RoundTrip<BeginQueryRequest>(BeginQueryRequest{});
  (void)RoundTrip<EndQueryRequest>(EndQueryRequest{});
}

void TestResponses() {
  const auto info =
      RoundTrip<DatabaseInfo>(DatabaseInfo{.dims = 128,
                                           .num_vectors = 1000000,
                                           .num_lists = 33334,
                                           .nprobe = 183,
                                           .pir_element_size = 3});
  EXPECT(info.dims == 128 && info.num_vectors == 1000000);
  EXPECT(info.num_lists == 33334 && info.nprobe == 183);
  EXPECT(info.pir_element_size == 3);

  const CentroidDistancesResponse centroid{.ciphertexts = {{1, 2}, {3}},
                                           .labels = {5, 0, 4294967295u}};
  const auto c = RoundTrip<CentroidDistancesResponse>(centroid);
  EXPECT(c.ciphertexts == centroid.ciphertexts && c.labels == centroid.labels);

  EXPECT(RoundTrip<SelectClustersResponse>(SelectClustersResponse{42}).rows ==
         42);
  const FetchListsResponse fetch{{{{4}}, {{5, 6}, {}}}};
  EXPECT(RoundTrip<FetchListsResponse>(fetch).replies == fetch.replies);
  const auto n = RoundTrip<NearestPointsResponse>(
      NearestPointsResponse{.ciphertexts = {{1}}, .points = 1440});
  EXPECT(n.points == 1440 && n.ciphertexts.size() == 1);
  EXPECT(RoundTrip<ErrorResponse>(ErrorResponse{"no session"}).message ==
         "no session");
  (void)RoundTrip<HelloResponse>(HelloResponse{});
  (void)RoundTrip<GoodbyeResponse>(GoodbyeResponse{});
  (void)RoundTrip<BeginQueryResponse>(BeginQueryResponse{});
  (void)RoundTrip<EndQueryResponse>(EndQueryResponse{});
}

void TestPlaintextApisAreNotServed() {
  common::grpc::pb::Request request;
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { common::grpc::ToProto(SearchRequest{{1.0f}, 1}, request); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { common::grpc::ToProto(GetVectorsRequest{{1}}, request); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { common::grpc::ToProto(ShutdownRequest{}, request); }));
  common::grpc::pb::Response response;
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { common::grpc::ToProto(GetVectorsResponse{}, response); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)common::grpc::FromProto(common::grpc::pb::Request{}); }));
  EXPECT(testing::Throws<std::invalid_argument>(
      [&] { (void)common::grpc::FromProto(common::grpc::pb::Response{}); }));
}

}  // namespace

int main() {
  TestRequests();
  TestResponses();
  TestPlaintextApisAreNotServed();
  return 0;
}
