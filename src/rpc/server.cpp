// SPDX-License-Identifier: Apache-2.0
#include "src/rpc/server.hpp"

#include <exception>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

#include "src/utils/bfv.hpp"
#include "src/utils/quantize.hpp"

namespace caracal::rpc {

Server::Server(api::QueryService service, Channel& channel,
               std::shared_ptr<yacl::link::Context> mpc_link)
    : service_(std::move(service)),
      channel_(channel),
      mpc_link_(std::move(mpc_link)) {}

mpc::Session& Server::Mpc() {
  if (mpc_ == nullptr) {
    mpc_ = std::make_unique<mpc::Session>(mpc_link_);
  }
  return *mpc_;
}

ClientSession& Server::OpenSession() {
  if (!session_.has_value()) {
    throw std::runtime_error("no session: send Hello first");
  }
  return *session_;
}

PendingQuery& Server::OpenQuery() {
  (void)OpenSession();
  if (!query_.has_value()) {
    throw std::runtime_error("no query: send BeginQuery first");
  }
  return *query_;
}

std::size_t Server::Run() {
  std::size_t answered = 0;
  while (true) {
    Request request;
    try {
      request = channel_.ReceiveRequest();
    } catch (const ChannelClosed&) {
      return answered;
    }

    const bool stop = std::holds_alternative<ShutdownRequest>(request);
    try {
      channel_.SendResponse(Handle(request));
    } catch (const ChannelClosed&) {
      return answered;
    }
    ++answered;
    if (after_response_) {
      auto work = std::move(after_response_);
      after_response_ = nullptr;
      try {
        work();
      } catch (const std::exception&) {
        // The joint computation failed midway; the client cannot recover
        // the session, so end it rather than leave it waiting.
        channel_.Close();
        return answered;
      }
    }
    if (stop) {
      return answered;
    }
  }
}

Response Server::HandleHello(const HelloRequest& r) {
  if (session_.has_value()) {
    throw std::runtime_error("a session is already open: send Goodbye first");
  }
  if (r.pir_public_keys.size() != 2 || r.pir_galois_keys.size() != 2) {
    throw std::invalid_argument("Hello needs PIR keys for both layers");
  }
  const pir::PirParams pir_params = service_.pir_params();

  // Built aside and installed only once everything loaded, so a bad Hello
  // leaves no half-open session.
  ClientSession s;
  s.he = std::make_unique<utils::HeServer>(
      utils::BfvParams{.poly_degree = r.poly_degree,
                       .plain_bits = r.plain_bits},
      r.public_key);
  const auto he_params = pir::PirHeParams();
  for (std::size_t layer = 0; layer < 2; ++layer) {
    s.pir_he[layer] = std::make_unique<utils::HeServer>(
        he_params[layer], r.pir_public_keys[layer]);
  }
  s.pir = std::make_unique<pir::PirServer>(pir_params, *s.pir_he[0],
                                           *s.pir_he[1], r.pir_galois_keys[0],
                                           r.pir_galois_keys[1]);
  session_ = std::move(s);
  return HelloResponse{};
}

Response Server::HandleCentroidDistances(const CentroidDistancesRequest& r) {
  ClientSession& s = OpenSession();
  PendingQuery& q = OpenQuery();
  if (q.distances_done) {
    // A second query vector under the same shuffle would link the two.
    throw std::runtime_error(
        "CentroidDistances already ran in this query: start a new one");
  }
  std::vector<seal::Ciphertext> enc_query;
  enc_query.reserve(r.encrypted_query.size());
  for (const auto& bytes : r.encrypted_query) {
    enc_query.push_back(utils::LoadCiphertext(s.he->context(), bytes));
  }

  snapshot::EncryptedCentroidDistances table =
      service_.CentroidDistanceShares(q.snapshot, *s.he, enc_query);

  // The server's shares stay here for the next protocol steps.
  q.centroid_distance_shares = std::move(table.server_shares);
  q.labels = table.labels;
  q.distances_done = true;

  CentroidDistancesResponse response;
  response.labels = std::move(table.labels);
  for (const seal::Ciphertext& ct : table.for_client) {
    response.ciphertexts.push_back(utils::SaveSeal(ct));
  }
  return response;
}

Response Server::HandleSelectClusters(const SelectClustersRequest& r) {
  if (mpc_link_ == nullptr) {
    throw std::runtime_error("server has no MPC link");
  }
  ClientSession& s = OpenSession();
  PendingQuery& q = OpenQuery();
  if (!q.distances_done) {
    throw std::runtime_error("no distances yet: call CentroidDistances first");
  }
  if (q.selected.has_value()) {
    throw std::runtime_error("SelectClusters already ran in this query");
  }
  const std::size_t rows = q.labels.size();
  if (r.nprobe == 0 || r.num_bins < r.nprobe || r.num_bins > rows) {
    throw std::invalid_argument("need 1 <= nprobe <= num_bins <= rows");
  }
  const std::size_t bits = s.he->params().plain_bits;
  // Secure comparison needs every distance below 2^(bits-1) - 1.
  if (utils::MaxQuantizedDistance(service_.dims()) >=
      (std::uint64_t{1} << (bits - 1)) - 1) {
    throw std::invalid_argument("distances too large for secure comparison");
  }

  // Validated: answer first, then run the server's half once the response
  // is out, so a rejected request never leaves the client inside the MPC.
  after_response_ = [this, nprobe = r.nprobe, num_bins = r.num_bins, bits] {
    PendingQuery& query = *query_;
    const mpc::SharedPairs mine{query.centroid_distance_shares,
                                query.labels};  // client's label share: 0
    mpc::Session& session = Mpc();
    mpc::SharedPairs winners =
        mpc::ApproxTopK(session, mine, nprobe, num_bins, {.bits = bits});
    // Open the selected labels to the client only.
    (void)mpc::RevealTo(session, winners.ids, mpc::kClientRank, bits);
    query.selected = std::move(winners);
    query.nprobe = nprobe;
  };
  return SelectClustersResponse{rows};
}

Response Server::HandleSelectSingle(const SelectSingleRequest& r) {
  ClientSession& s = OpenSession();
  PendingQuery& q = OpenQuery();
  if (!q.selected.has_value()) {
    throw std::runtime_error("no clusters selected: call SelectClusters first");
  }
  if (q.list_shares.size() >= q.nprobe) {
    // More lists than were selected would give the client shares of more of
    // the database than the protocol allows.
    throw std::runtime_error("already fetched nprobe lists in this query");
  }
  const pir::EncodedSelector selector = s.pir->LoadSelector(r.selector);
  pir::Answer answer = service_.SelectSingle(*s.pir, q.snapshot, selector);
  q.list_shares.push_back(std::move(answer.server_shares));
  return SelectSingleResponse{answer.for_client.ToBytes()};
}

Response Server::Handle(const Request& request) {
  try {
    return std::visit(
        [&](const auto& r) -> Response {
          using T = std::decay_t<decltype(r)>;
          if constexpr (std::is_same_v<T, InfoRequest>) {
            DatabaseInfo info{.dims = service_.dims(),
                              .num_vectors = service_.num_vectors(),
                              .num_lists = service_.num_lists(),
                              .nprobe = service_.nprobe()};
            try {
              info.pir_points_per_list = service_.pir_layout().points_per_list;
            } catch (const std::invalid_argument&) {
              // The index does not fit the PIR layout: 0, Hello refused.
            }
            return info;
          } else if constexpr (std::is_same_v<T, SearchRequest>) {
            return SearchResponse{service_.Search(r.query, r.k)};
          } else if constexpr (std::is_same_v<T, GetVectorsRequest>) {
            return GetVectorsResponse{service_.GetVectors(r.ids)};
          } else if constexpr (std::is_same_v<T, HelloRequest>) {
            return HandleHello(r);
          } else if constexpr (std::is_same_v<T, GoodbyeRequest>) {
            (void)OpenSession();
            query_.reset();
            session_.reset();
            return GoodbyeResponse{};
          } else if constexpr (std::is_same_v<T, BeginQueryRequest>) {
            (void)OpenSession();
            if (query_.has_value()) {
              throw std::runtime_error(
                  "a query is already open: send EndQuery first");
            }
            query_.emplace(PendingQuery{.snapshot = service_.NewSnapshot()});
            return BeginQueryResponse{};
          } else if constexpr (std::is_same_v<T, EndQueryRequest>) {
            const PendingQuery& q = OpenQuery();
            if (query_observer_) {
              query_observer_(q);
            }
            query_.reset();
            return EndQueryResponse{};
          } else if constexpr (std::is_same_v<T, CentroidDistancesRequest>) {
            return HandleCentroidDistances(r);
          } else if constexpr (std::is_same_v<T, SelectClustersRequest>) {
            return HandleSelectClusters(r);
          } else if constexpr (std::is_same_v<T, SelectSingleRequest>) {
            return HandleSelectSingle(r);
          } else {
            static_assert(std::is_same_v<T, ShutdownRequest>);
            return ShutdownResponse{};
          }
        },
        request);
  } catch (const std::exception& e) {
    return ErrorResponse{e.what()};
  }
}

}  // namespace caracal::rpc
