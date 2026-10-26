#include "src/client/client.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "src/common/he/bfv.hpp"
#include "src/common/mpc/point_distances.hpp"
#include "src/common/mpc/secure_topk.hpp"
#include "src/common/pir/pack_layout.hpp"

namespace caracal::client {

using client::he::HeClient;
using client::pir::kNoLabel;
using client::pir::PirClient;
using client::pir::PlaceLabels;
using common::protocol::BeginQueryRequest;
using common::protocol::BeginQueryResponse;
using common::protocol::CentroidDistancesRequest;
using common::protocol::CentroidDistancesResponse;
using common::protocol::Channel;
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

Client::Client(Channel& channel, std::shared_ptr<yacl::link::Context> mpc_link,
               common::he::BfvParams he_params)
    : channel_(channel),
      quantizer_(common::quant::MakeQuantizer()),
      he_(he_params),
      mpc_link_(std::move(mpc_link)) {
  const auto pir_params = common::pir::PirHeParams();
  for (std::size_t layer = 0; layer < 2; ++layer) {
    pir_he_[layer] = std::make_unique<HeClient>(pir_params[layer]);
  }
}

namespace {

template <typename T>
T Expect(Response response) {
  if (auto* error = std::get_if<ErrorResponse>(&response)) {
    throw ServerError(error->message);
  }
  if (auto* answer = std::get_if<T>(&response)) {
    return std::move(*answer);
  }
  throw std::logic_error("Client: server sent the wrong response type");
}

}  // namespace

template <typename T>
T Client::Call(Request request) {
  Response response;
  {
    std::lock_guard lock(mu_);
    channel_.SendRequest(std::move(request));
    response = channel_.ReceiveResponse();
  }
  return Expect<T>(std::move(response));
}

DatabaseInfo Client::Info() { return Call<DatabaseInfo>(InfoRequest{}); }

std::vector<std::uint32_t> Client::Search(std::span<const std::float32_t> query,
                                          std::size_t k) {
  return Call<SearchResponse>(SearchRequest{{query.begin(), query.end()}, k})
      .ids;
}

std::vector<std::vector<std::float32_t>> Client::GetVectors(
    std::span<const std::uint32_t> ids) {
  return Call<GetVectorsResponse>(GetVectorsRequest{{ids.begin(), ids.end()}})
      .vectors;
}

void Client::Shutdown() { (void)Call<ShutdownResponse>(ShutdownRequest{}); }

DatabaseInfo Client::Hello() {
  const DatabaseInfo info = Info();
  if (info.pir_element_size == 0) {
    throw ServerError("the database does not support PIR");
  }
  common::pir::BucketLayout buckets(info.num_lists, info.nprobe);
  const common::pir::PirParams params{.num_elements = buckets.capacity(),
                                      .element_coeffs = info.pir_element_size};
  auto pir = std::make_unique<PirClient>(params, *pir_he_[0], *pir_he_[1]);
  const auto galois = pir->GaloisKeysBytes();

  (void)Call<HelloResponse>(
      HelloRequest{.poly_degree = he_.params().poly_degree,
                   .plain_bits = he_.params().plain_bits,
                   .public_key = he_.public_key_bytes(),
                   .pir_public_keys = {pir_he_[0]->public_key_bytes(),
                                       pir_he_[1]->public_key_bytes()},
                   .pir_galois_keys = {galois[0], galois[1]}});
  buckets_ = std::move(buckets);
  pir_ = std::move(pir);
  info_ = info;
  return info;
}

void Client::Goodbye() {
  (void)Call<GoodbyeResponse>(GoodbyeRequest{});
  pir_.reset();
  buckets_.reset();
  info_.reset();
}

void Client::BeginQuery() {
  (void)Call<BeginQueryResponse>(BeginQueryRequest{});
}

void Client::EndQuery() { (void)Call<EndQueryResponse>(EndQueryRequest{}); }

FetchedLists Client::FetchLists(std::span<const std::uint32_t> labels) {
  if (pir_ == nullptr) {
    throw std::logic_error("Client::FetchLists: call Hello first");
  }
  const common::pir::BucketLayout& layout = *buckets_;
  FetchedLists out;
  out.labels = PlaceLabels(layout, labels);
  const std::size_t buckets = layout.num_buckets();
  FetchListsRequest request;
  request.selectors.resize(buckets);
  std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t b = 0; b < buckets; ++b) {
    try {
      const std::size_t cell = out.labels[b] == kNoLabel
                                   ? layout.padding_cell(b)
                                   : layout.cell(b, out.labels[b]);
      request.selectors[b] = pir_->EncodeSelector(cell).ToBytes();
    } catch (...) {
#pragma omp critical(caracal_fetch_error)
      if (!error) {
        error = std::current_exception();
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
  for (const auto& selector : request.selectors) {
    for (const auto& bytes : selector) {
      out.bytes_sent += bytes.size();
    }
  }

  const FetchListsResponse response =
      Call<FetchListsResponse>(std::move(request));
  if (response.replies.size() != buckets) {
    throw std::logic_error("Client: one PIR reply per bucket expected");
  }
  out.shares.resize(buckets);
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t b = 0; b < buckets; ++b) {
    try {
      out.shares[b] = pir_->DecodeReply(pir_->LoadReply(response.replies[b]));
    } catch (...) {
#pragma omp critical(caracal_fetch_error)
      if (!error) {
        error = std::current_exception();
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
  for (const auto& reply : response.replies) {
    for (const auto& bytes : reply) {
      out.bytes_received += bytes.size();
    }
  }
  return out;
}

const common::pir::PirParams& Client::pir_params() const {
  if (pir_ == nullptr) {
    throw std::logic_error("Client::pir_params: call Hello first");
  }
  return pir_->params();
}

CentroidShareTable Client::CentroidDistanceShares(
    std::span<const std::float32_t> query) {
  std::vector<std::uint32_t> q8 = quantizer_->Quantize(query);
  const std::uint64_t q2 = common::quant::SquaredNorm(q8);
  const std::uint64_t t = he_.plain_modulus();
  const std::size_t n = he_.poly_degree();

  CentroidShareTable table;
  CentroidDistancesRequest request;
  request.encrypted_query.reserve(q8.size());
  for (const std::uint32_t v : q8) {
    request.encrypted_query.push_back(
        common::he::SaveSeal(he_.Encrypt(std::vector<std::uint64_t>{v})));
    table.bytes_sent += request.encrypted_query.back().size();
  }

  CentroidDistancesResponse response =
      Call<CentroidDistancesResponse>(std::move(request));
  const std::size_t rows = response.labels.size();
  if (response.ciphertexts.size() != (rows + n - 1) / n) {
    throw std::logic_error("Client: share table and ciphertexts disagree");
  }

  table.labels = std::move(response.labels);
  table.distance_shares.resize(rows);
  for (std::size_t c = 0; c < response.ciphertexts.size(); ++c) {
    table.bytes_received += response.ciphertexts[c].size();
    const std::vector<std::uint64_t> ip_shares = he_.Decrypt(
        common::he::LoadCiphertext(he_.context(), response.ciphertexts[c]));
    for (std::size_t i = 0; i < n && c * n + i < rows; ++i) {
      table.distance_shares[c * n + i] =
          static_cast<std::uint32_t>((q2 - 2 * ip_shares[i]) & (t - 1));
    }
  }
  table.bytes_received += table.labels.size() * sizeof(std::uint32_t);
  query8_ = std::move(q8);
  return table;
}

std::vector<std::uint32_t> Client::SelectClusters(
    const CentroidShareTable& table) {
  if (!info_.has_value()) {
    throw std::logic_error("Client::SelectClusters: call Hello first");
  }
  const std::size_t nprobe = info_->nprobe;
  return SelectClusters(
      table, nprobe,
      std::min(table.labels.size(), nprobe * kApproxTopKBinsPerCluster));
}

std::vector<std::uint32_t> Client::SelectClusters(
    const CentroidShareTable& table, std::size_t nprobe, std::size_t num_bins) {
  if (mpc_link_ == nullptr) {
    throw std::logic_error("Client::SelectClusters: no MPC link");
  }
  const std::size_t bits = he_.params().plain_bits;
  std::lock_guard lock(mu_);
  channel_.SendRequest(SelectClustersRequest{nprobe, num_bins});
  const auto ack = Expect<SelectClustersResponse>(channel_.ReceiveResponse());
  if (ack.rows != table.labels.size()) {
    throw std::logic_error("Client: unexpected SelectClusters response");
  }

  const common::mpc::SharedPairs mine{
      table.distance_shares,
      std::vector<std::uint32_t>(table.labels.size(), 0)};
  if (mpc_ == nullptr) {
    mpc_ = std::make_unique<common::mpc::Session>(mpc_link_);
  }
  const common::mpc::SharedPairs winners =
      common::mpc::SecureTopK(*mpc_, {.bits = bits})
          .ApproxTopK(mine, nprobe, num_bins);
  return common::mpc::RevealTo(*mpc_, winners.ids, common::mpc::kClientRank,
                               bits);
}

std::vector<std::uint32_t> Client::NearestPoints(const FetchedLists& lists,
                                                 std::size_t k) {
  if (!info_.has_value()) {
    throw std::logic_error("Client::NearestPoints: call Hello first");
  }
  if (mpc_link_ == nullptr) {
    throw std::logic_error("Client::NearestPoints: no MPC link");
  }
  if (query8_.size() != info_->dims) {
    throw std::logic_error(
        "Client::NearestPoints: call CentroidDistanceShares first");
  }
  const std::size_t bits = he_.params().plain_bits;
  const std::size_t n = he_.poly_degree();
  std::vector<std::uint32_t> shares;
  for (const auto& list : lists.shares) {
    shares.insert(shares.end(), list.begin(), list.end());
  }

  std::lock_guard lock(mu_);
  channel_.SendRequest(NearestPointsRequest{k});
  const auto reply = Expect<NearestPointsResponse>(channel_.ReceiveResponse());
  const std::size_t width = common::pir::PackedPointValues(info_->dims);
  if (reply.points * width != shares.size() ||
      reply.ciphertexts.size() != (reply.points + n - 1) / n) {
    throw std::logic_error("Client: unexpected NearestPoints response");
  }

  std::vector<std::uint32_t> ip_shares(reply.points);
  for (std::size_t c = 0; c < reply.ciphertexts.size(); ++c) {
    const std::vector<std::uint64_t> plain = he_.Decrypt(
        common::he::LoadCiphertext(he_.context(), reply.ciphertexts[c]));
    for (std::size_t i = 0; i < n && c * n + i < reply.points; ++i) {
      ip_shares[c * n + i] = static_cast<std::uint32_t>(plain[i]);
    }
  }

  if (mpc_ == nullptr) {
    mpc_ = std::make_unique<common::mpc::Session>(mpc_link_);
  }
  const common::mpc::SharedPairs pairs =
      common::mpc::PointDistances(*mpc_, info_->dims)
          .Client(shares, query8_, ip_shares);
  const common::mpc::SharedPairs nearest =
      common::mpc::SecureTopK(*mpc_, {.bits = bits}).ExactTopK(pairs, k);
  std::vector<std::uint32_t> ids =
      common::mpc::RevealTo(*mpc_, nearest.ids, common::mpc::kClientRank, bits);
  std::erase(ids, common::pir::kPaddingId);
  return ids;
}

std::vector<std::uint32_t> Client::PrivateSearch(
    std::span<const std::float32_t> query, std::size_t k) {
  BeginQuery();
  const CentroidShareTable table = CentroidDistanceShares(query);
  const std::vector<std::uint32_t> labels = SelectClusters(table);
  const FetchedLists lists = FetchLists(labels);
  std::vector<std::uint32_t> ids = NearestPoints(lists, k);
  EndQuery();
  return ids;
}

}  // namespace caracal::client
