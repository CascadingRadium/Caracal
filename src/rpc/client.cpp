// SPDX-License-Identifier: Apache-2.0
#include "src/rpc/client.hpp"

#include <stdexcept>
#include <utility>
#include <variant>

#include "src/mpc/secure_topk.hpp"
#include "src/utils/bfv.hpp"
#include "src/utils/quantize.hpp"

namespace caracal::rpc {

Client::Client(Channel& channel, std::shared_ptr<yacl::link::Context> mpc_link,
               utils::BfvParams he_params)
    : channel_(channel), he_(he_params), mpc_link_(std::move(mpc_link)) {
  const auto pir_params = pir::PirHeParams();
  for (std::size_t layer = 0; layer < 2; ++layer) {
    pir_he_[layer] = std::make_unique<utils::HeClient>(pir_params[layer]);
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

std::vector<data::VectorId> Client::Search(
    std::span<const std::float32_t> query, std::size_t k) {
  return Call<SearchResponse>(
             SearchRequest{{query.begin(), query.end()}, k})
      .ids;
}

std::vector<std::vector<std::float32_t>> Client::GetVectors(
    std::span<const data::VectorId> ids) {
  return Call<GetVectorsResponse>(GetVectorsRequest{{ids.begin(), ids.end()}})
      .vectors;
}

void Client::Shutdown() { (void)Call<ShutdownResponse>(ShutdownRequest{}); }

DatabaseInfo Client::Hello() {
  const DatabaseInfo info = Info();
  if (info.pir_points_per_list == 0) {
    throw ServerError("the database does not support PIR");
  }
  // The PIR grid (and so the Galois keys) depends on the database's shape.
  const snapshot::PirLayout layout{.dims = info.dims,
                                   .points_per_list = info.pir_points_per_list};
  const pir::PirParams params{.num_elements = info.num_lists,
                              .element_coeffs = layout.element_values()};
  auto pir = std::make_unique<pir::PirClient>(params, *pir_he_[0], *pir_he_[1]);
  const auto galois = pir->GaloisKeysBytes();

  (void)Call<HelloResponse>(HelloRequest{
      .poly_degree = he_.params().poly_degree,
      .plain_bits = he_.params().plain_bits,
      .public_key = he_.public_key_bytes(),
      .pir_public_keys = {pir_he_[0]->public_key_bytes(),
                          pir_he_[1]->public_key_bytes()},
      .pir_galois_keys = {galois[0], galois[1]}});
  pir_ = std::move(pir);
  pir_layout_ = layout;
  return info;
}

void Client::Goodbye() {
  (void)Call<GoodbyeResponse>(GoodbyeRequest{});
  pir_.reset();
}

void Client::BeginQuery() { (void)Call<BeginQueryResponse>(BeginQueryRequest{}); }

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

const snapshot::PirLayout& Client::pir_layout() const {
  if (pir_ == nullptr) {
    throw std::logic_error("Client::pir_layout: call Hello first");
  }
  return pir_layout_;
}

CentroidShareTable Client::CentroidDistanceShares(
    std::span<const std::float32_t> query) {
  const std::vector<std::uint32_t> q8 = utils::Quantize8(query);
  const std::uint64_t q2 = utils::SquaredNorm(q8);
  const std::uint64_t t = he_.plain_modulus();
  const std::size_t n = he_.poly_degree();

  CentroidShareTable table;
  CentroidDistancesRequest request;
  request.encrypted_query.reserve(q8.size());
  for (const std::uint32_t v : q8) {
    request.encrypted_query.push_back(
        utils::SaveSeal(he_.Encrypt(std::vector<std::uint64_t>{v})));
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
    const std::vector<std::uint64_t> ip_shares =
        he_.Decrypt(utils::LoadCiphertext(he_.context(), response.ciphertexts[c]));
    for (std::size_t i = 0; i < n && c * n + i < rows; ++i) {
      // Unsigned arithmetic wraps mod 2^64, a multiple of t = 2^bits.
      table.distance_shares[c * n + i] =
          static_cast<std::uint32_t>((q2 - 2 * ip_shares[i]) & (t - 1));
    }
  }
  table.bytes_received += table.labels.size() * sizeof(std::uint32_t);
  return table;
}



std::vector<std::uint32_t> Client::SelectClusters(const CentroidShareTable& table,
                                                  std::size_t nprobe,
                                                  std::size_t num_bins) {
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
  const mpc::SharedPairs mine{table.distance_shares,
                              std::vector<std::uint32_t>(table.labels.size(), 0)};
  if (mpc_ == nullptr) {  // joint setup, at the same time as the server's
    mpc_ = std::make_unique<mpc::Session>(mpc_link_);
  }
  const mpc::SharedPairs winners =
      mpc::ApproxTopK(*mpc_, mine, nprobe, num_bins, {.bits = bits});
  return mpc::RevealTo(*mpc_, winners.ids, mpc::kClientRank, bits);
}

}  // namespace caracal::rpc
