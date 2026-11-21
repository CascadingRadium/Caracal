#include "src/client/client.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
using client::pir::CellOf;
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
using common::protocol::HelloRequest;
using common::protocol::HelloResponse;
using common::protocol::InfoRequest;
using common::protocol::NearestPointsRequest;
using common::protocol::NearestPointsResponse;
using common::protocol::Request;
using common::protocol::Response;
using common::protocol::SelectClustersRequest;
using common::protocol::SelectClustersResponse;

Client::Client(Channel& channel, std::shared_ptr<yacl::link::Context> mpc_link)
    : channel_(channel),
      quantizer_(common::quant::MakeQuantizer()),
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

DatabaseInfo Client::Hello() {
  const DatabaseInfo info = Info();
  if (info.pir_element_size == 0) {
    throw ServerError("the database does not support PIR");
  }
  Layout buckets = info.layout == common::pir::LayoutKind::kCuckoo
                       ? Layout(std::in_place_type<common::pir::CuckooLayout>,
                                info.num_lists, info.nprobe)
                       : Layout(std::in_place_type<common::pir::BucketLayout>,
                                info.num_lists, info.num_buckets);
  const common::pir::PirParams params{
      .num_elements =
          std::visit([](const auto& l) { return l.capacity(); }, buckets),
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

void Client::BeginQuery() {
  (void)Call<BeginQueryResponse>(BeginQueryRequest{});
}

void Client::EndQuery() { (void)Call<EndQueryResponse>(EndQueryRequest{}); }

std::vector<std::vector<std::uint32_t>> Client::FetchLists(
    std::span<const std::uint32_t> labels) {
  const Layout& layout = *buckets_;
  const std::vector<std::uint32_t> placed =
      std::visit([&](const auto& l) { return PlaceLabels(l, labels); }, layout);
  const std::size_t buckets =
      std::visit([](const auto& l) { return l.num_buckets(); }, layout);
  FetchListsRequest request;
  request.selectors.resize(buckets);
  std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t b = 0; b < buckets; ++b) {
    try {
      const std::size_t cell = std::visit(
          [&](const auto& l) {
            return placed[b] == kNoLabel ? l.padding_cell(b)
                                         : CellOf(l, b, placed[b]);
          },
          layout);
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

  const FetchListsResponse response =
      Call<FetchListsResponse>(std::move(request));
  if (response.replies.size() != buckets) {
    throw std::logic_error("Client: one PIR reply per bucket expected");
  }
  std::vector<std::vector<std::uint32_t>> shares(buckets);
#pragma omp parallel for schedule(dynamic, 1)
  for (std::size_t b = 0; b < buckets; ++b) {
    try {
      shares[b] = pir_->DecodeReply(pir_->LoadReply(response.replies[b]));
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
  return shares;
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
    const std::vector<std::uint64_t> ip_shares = he_.Decrypt(
        common::he::LoadCiphertext(he_.context(), response.ciphertexts[c]));
    for (std::size_t i = 0; i < n && c * n + i < rows; ++i) {
      table.distance_shares[c * n + i] =
          static_cast<std::uint32_t>((q2 - 2 * ip_shares[i]) & (t - 1));
    }
  }
  query8_ = std::move(q8);
  return table;
}

std::vector<std::uint32_t> Client::SelectClusters(
    const CentroidShareTable& table) {
  const std::size_t nprobe = info_->nprobe;
  const std::size_t num_bins =
      std::min(table.labels.size(), nprobe * kApproxTopKBinsPerCluster);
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

std::vector<std::uint32_t> Client::NearestPoints(
    const std::vector<std::vector<std::uint32_t>>& lists, std::size_t k) {
  const std::size_t bits = he_.params().plain_bits;
  const std::size_t n = he_.poly_degree();
  std::vector<std::uint32_t> shares;
  for (const auto& list : lists) {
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
  if (!info_.has_value()) {
    throw std::logic_error("Client::PrivateSearch: call Hello first");
  }
  static const bool log_stages = std::getenv("CARACAL_LOG_STAGES") != nullptr;
  using Clock = std::chrono::steady_clock;
  std::array<Clock::time_point, 5> at;
  at[0] = Clock::now();
  BeginQuery();
  const CentroidShareTable table = CentroidDistanceShares(query);
  at[1] = Clock::now();
  const std::vector<std::uint32_t> labels = SelectClusters(table);
  at[2] = Clock::now();
  const std::vector<std::vector<std::uint32_t>> lists = FetchLists(labels);
  at[3] = Clock::now();
  std::vector<std::uint32_t> ids = NearestPoints(lists, k);
  EndQuery();
  at[4] = Clock::now();
  if (log_stages) {
    const auto ms = [&](std::size_t i) {
      return std::chrono::duration<double, std::milli>(at[i + 1] - at[i])
          .count();
    };
    std::fprintf(stderr,
                 "caracal: stages_ms centroid=%.1f select=%.1f fetch=%.1f "
                 "nearest=%.1f buckets=%zu\n",
                 ms(0), ms(1), ms(2), ms(3), lists.size());
  }
  return ids;
}

}  // namespace caracal::client
