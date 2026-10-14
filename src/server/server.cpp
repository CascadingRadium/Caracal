#include "src/server/server.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

#include "src/common/he/bfv.hpp"
#include "src/common/mpc/point_distances.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/server/query/query.hpp"

namespace caracal::server {

using common::protocol::BeginQueryRequest;
using common::protocol::BeginQueryResponse;
using common::protocol::CentroidDistancesRequest;
using common::protocol::CentroidDistancesResponse;
using common::protocol::Channel;
using common::protocol::ChannelClosed;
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

Server::Server(QueryService service, Channel& channel,
               std::shared_ptr<yacl::link::Context> mpc_link)
    : service_(std::move(service)),
      channel_(channel),
      mpc_link_(std::move(mpc_link)) {}

common::mpc::Session& Server::Mpc() {
  if (mpc_ == nullptr) {
    mpc_ = std::make_unique<common::mpc::Session>(mpc_link_);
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
  // Batch PIR (step 5): every bucket is a grid of the same capacity, so one
  // PIR server, and one set of the client's Galois keys, serves them all.
  const common::pir::PirParams pir_params = service_.bucket_pir_params();

  // Built aside and installed only once everything loaded, so a bad Hello
  // leaves no half-open session.
  ClientSession s;
  s.he = std::make_unique<HeServer>(
      common::he::BfvParams{.poly_degree = r.poly_degree,
                            .plain_bits = r.plain_bits},
      r.public_key);
  const auto he_params = common::pir::PirHeParams();
  for (std::size_t layer = 0; layer < 2; ++layer) {
    s.pir_he[layer] =
        std::make_unique<HeServer>(he_params[layer], r.pir_public_keys[layer]);
  }
  s.pir =
      std::make_unique<PirServer>(pir_params, *s.pir_he[0], *s.pir_he[1],
                                  r.pir_galois_keys[0], r.pir_galois_keys[1]);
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
    enc_query.push_back(common::he::LoadCiphertext(s.he->context(), bytes));
  }

  snapshot::EncryptedCentroidDistances table =
      service_.CentroidDistanceShares(q.snapshot, *s.he, enc_query);

  // The server's shares stay here for the next protocol steps.
  q.centroid_distance_shares = std::move(table.server_shares);
  q.labels = table.labels;
  q.encrypted_query = std::move(enc_query);
  q.distances_done = true;

  CentroidDistancesResponse response;
  response.labels = std::move(table.labels);
  for (const seal::Ciphertext& ct : table.for_client) {
    response.ciphertexts.push_back(common::he::SaveSeal(ct));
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
  const query::Selection selection =
      query::ValidateSelection(rows, r.nprobe, r.num_bins);
  const std::size_t bits = s.he->params().plain_bits;

  // Validated: answer first, then run the server's half once the response
  // is out, so a rejected request never leaves the client inside the MPC.
  after_response_ = [this, nprobe = selection.nprobe(),
                     num_bins = selection.num_bins(), bits] {
    PendingQuery& query = *query_;
    const common::mpc::SharedPairs mine{
        query.centroid_distance_shares,
        query.labels};  // client's label share: 0
    common::mpc::Session& session = Mpc();
    common::mpc::SharedPairs winners =
        common::mpc::SecureTopK(session, {.bits = bits})
            .ApproxTopK(mine, nprobe, num_bins);
    // Open the selected labels to the client only.
    (void)common::mpc::RevealTo(session, winners.ids, common::mpc::kClientRank,
                                bits);
    query.selected = std::move(winners);
    query.nprobe = nprobe;
  };
  return SelectClustersResponse{rows};
}

Response Server::HandleFetchLists(const FetchListsRequest& r) {
  ClientSession& s = OpenSession();
  PendingQuery& q = OpenQuery();
  if (!q.selected.has_value()) {
    throw std::runtime_error("no clusters selected: call SelectClusters first");
  }
  if (!q.list_shares.empty()) {
    throw std::runtime_error("FetchLists already ran in this query");
  }
  const common::pir::BucketLayout& layout = service_.buckets();
  if (q.nprobe > layout.batch_size()) {
    throw std::runtime_error(
        "FetchLists: more lists selected than the batch PIR buckets hold");
  }
  if (r.selectors.size() != layout.num_buckets()) {
    // One selector per bucket bounds what the client gets to the shares of
    // num_buckets lists, as the protocol allows.
    throw std::runtime_error("FetchLists needs one selector per bucket");
  }
  std::vector<common::pir::EncodedSelector> selectors;
  selectors.reserve(r.selectors.size());
  for (const auto& bytes : r.selectors) {
    selectors.push_back(s.pir->LoadSelector(bytes));
  }
  std::vector<Answer> answers =
      service_.FetchLists(*s.pir, q.snapshot, selectors, r.parallelism);

  FetchListsResponse response;
  response.replies.reserve(answers.size());
  for (Answer& answer : answers) {
    q.list_shares.push_back(std::move(answer.server_shares));
    response.replies.push_back(answer.for_client.ToBytes());
  }
  return response;
}

Response Server::HandleNearestPoints(const NearestPointsRequest& r) {
  if (mpc_link_ == nullptr) {
    throw std::runtime_error("server has no MPC link");
  }
  ClientSession& s = OpenSession();
  PendingQuery& q = OpenQuery();
  if (q.list_shares.empty()) {
    throw std::runtime_error("no lists fetched: call FetchLists first");
  }
  if (q.nearest.has_value()) {
    throw std::runtime_error("NearestPoints already ran in this query");
  }
  const std::size_t bits = s.he->params().plain_bits;
  if (bits != common::mpc::kDefaultShareBits) {
    throw std::runtime_error("NearestPoints needs 24-bit distance shares");
  }
  const std::size_t dims = service_.dims();
  std::vector<std::uint32_t> shares;
  for (const auto& list : q.list_shares) {
    shares.insert(shares.end(), list.begin(), list.end());
  }
  const std::size_t points =
      shares.size() / common::pir::PackedPointValues(dims);
  if (r.k == 0 || r.k > points) {
    throw std::invalid_argument("NearestPoints needs 1 <= k <= fetched points");
  }

  // Step 6, server's local part: unpad masks first, so its share of every
  // coordinate is fixed; then <q, share> under the client's key, by H2A.
  auto prepared = std::make_shared<common::mpc::ServerPointShares>(
      common::mpc::PointDistances::PrepareServer(shares, dims));
  std::vector<seal::Ciphertext> cts =
      s.he->InnerProducts(q.encrypted_query, prepared->coordinate_rows, dims);
  std::vector<std::uint32_t> ip_shares = s.he->H2A(cts, points);

  after_response_ = [this, prepared, ip_shares = std::move(ip_shares), dims,
                     bits, k = r.k] {
    PendingQuery& query = *query_;
    common::mpc::Session& session = Mpc();
    const common::mpc::SharedPairs pairs =
        common::mpc::PointDistances(session, dims).Server(*prepared, ip_shares);
    common::mpc::SharedPairs nearest =
        common::mpc::SecureTopK(session, {.bits = bits}).ExactTopK(pairs, k);
    // Step 8: open the IDs to the client only.
    (void)common::mpc::RevealTo(session, nearest.ids, common::mpc::kClientRank,
                                bits);
    query.nearest = std::move(nearest);
  };

  NearestPointsResponse response{.ciphertexts = {}, .points = points};
  for (const seal::Ciphertext& ct : cts) {
    response.ciphertexts.push_back(common::he::SaveSeal(ct));
  }
  return response;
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
              info.pir_element_size = service_.pir_params().element_coeffs;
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
          } else if constexpr (std::is_same_v<T, FetchListsRequest>) {
            return HandleFetchLists(r);
          } else if constexpr (std::is_same_v<T, NearestPointsRequest>) {
            return HandleNearestPoints(r);
          } else {
            return ShutdownResponse{};
          }
        },
        request);
  } catch (const std::exception& e) {
    return ErrorResponse{e.what()};
  }
}

}  // namespace caracal::server
