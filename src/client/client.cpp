#include "src/client/client.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>

#include "src/common/he/bfv.hpp"
#include "src/common/mpc/secure_topk.hpp"
#include "src/common/util/quantize.hpp"

namespace caracal::client {

using common::protocol::BeginQueryRequest;
using common::protocol::BeginQueryResponse;
using common::protocol::CentroidDistancesRequest;
using common::protocol::CentroidDistancesResponse;
using common::protocol::Channel;
using common::protocol::DatabaseInfo;
using common::protocol::EndQueryRequest;
using common::protocol::EndQueryResponse;
using common::protocol::ErrorResponse;
using common::protocol::GetVectorsRequest;
using common::protocol::GetVectorsResponse;
using common::protocol::GoodbyeRequest;
using common::protocol::GoodbyeResponse;
using common::protocol::HelloRequest;
using common::protocol::HelloResponse;
using common::protocol::InfoRequest;
using common::protocol::Request;
using common::protocol::Response;
using common::protocol::SearchRequest;
using common::protocol::SearchResponse;
using common::protocol::SelectClustersRequest;
using common::protocol::SelectClustersResponse;
using common::protocol::SelectSingleRequest;
using common::protocol::SelectSingleResponse;
using common::protocol::ShutdownRequest;
using common::protocol::ShutdownResponse;

Client::Client(Channel& channel, std::shared_ptr<yacl::link::Context> mpc_link,
               common::he::BfvParams he_params)
    : channel_(channel), he_(he_params), mpc_link_(std::move(mpc_link)) {
  const auto pir_params = common::pir::PirHeParams();
  for (std::size_t layer = 0; layer < 2; ++layer) {
    pir_he_[layer] = std::make_unique<HeClient>(pir_params[layer]);
  }
}

template <typename T>
T Client::Call(Request request) {
  Response response;
  {
    std::lock_guard lock(mu_);
    channel_.SendRequest(std::move(request));
    response = channel_.ReceiveResponse();
  }
  if (auto* error = std::get_if<ErrorResponse>(&response)) {
    throw ServerError(error->message);
  }
  if (auto* answer = std::get_if<T>(&response)) {
    return std::move(*answer);
  }
  throw std::logic_error("Client: server sent the wrong response type");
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
  // The PIR grid (and so the Galois keys) depends on the database's shape.
  const common::pir::PirParams params{.num_elements = info.num_lists,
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
  pir_ = std::move(pir);
  return info;
}

void Client::Goodbye() {
  (void)Call<GoodbyeResponse>(GoodbyeRequest{});
  pir_.reset();
}

void Client::BeginQuery() {
  (void)Call<BeginQueryResponse>(BeginQueryRequest{});
}

void Client::EndQuery() { (void)Call<EndQueryResponse>(EndQueryRequest{}); }

ListShare Client::SelectSingle(std::uint32_t label) {
  if (pir_ == nullptr) {
    throw std::logic_error("Client::SelectSingle: call Hello first");
  }
  ListShare out;
  SelectSingleRequest request{pir_->EncodeSelector(label).ToBytes()};
  for (const auto& bytes : request.selector) {
    out.bytes_sent += bytes.size();
  }
  const SelectSingleResponse response =
      Call<SelectSingleResponse>(std::move(request));
  for (const auto& bytes : response.reply) {
    out.bytes_received += bytes.size();
  }
  out.shares = pir_->DecodeReply(pir_->LoadReply(response.reply));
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
  const std::vector<std::uint32_t> q8 = common::util::Quantize8(query);
  const std::uint64_t q2 = common::util::SquaredNorm(q8);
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
      // Unsigned arithmetic wraps mod 2^64, a multiple of t = 2^bits.
      table.distance_shares[c * n + i] =
          static_cast<std::uint32_t>((q2 - 2 * ip_shares[i]) & (t - 1));
    }
  }
  table.bytes_received += table.labels.size() * sizeof(std::uint32_t);
  return table;
}

std::vector<std::uint32_t> Client::SelectClusters(
    const CentroidShareTable& table, std::size_t nprobe, std::size_t num_bins) {
  if (mpc_link_ == nullptr) {
    throw std::logic_error("Client::SelectClusters: no MPC link");
  }
  const std::size_t bits = he_.params().plain_bits;
  // The whole exchange (request, then the joint computation) is one call.
  std::lock_guard lock(mu_);
  channel_.SendRequest(SelectClustersRequest{nprobe, num_bins});
  const Response response = channel_.ReceiveResponse();
  if (const auto* error = std::get_if<ErrorResponse>(&response)) {
    throw ServerError(error->message);  // the server will not join the MPC
  }
  const auto* ack = std::get_if<SelectClustersResponse>(&response);
  if (ack == nullptr || ack->rows != table.labels.size()) {
    throw std::logic_error("Client: unexpected SelectClusters response");
  }

  // The client's share of each label is 0: the labels are public, the
  // server holds them in full.
  const common::mpc::SharedPairs mine{
      table.distance_shares,
      std::vector<std::uint32_t>(table.labels.size(), 0)};
  if (mpc_ == nullptr) {  // joint setup, at the same time as the server's
    mpc_ = std::make_unique<common::mpc::Session>(mpc_link_);
  }
  const common::mpc::SharedPairs winners =
      common::mpc::ApproxTopK(*mpc_, mine, nprobe, num_bins, {.bits = bits});
  return common::mpc::RevealTo(*mpc_, winners.ids, common::mpc::kClientRank,
                               bits);
}

}  // namespace caracal::client
