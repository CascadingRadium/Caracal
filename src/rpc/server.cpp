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

Response Server::HandleCentroidDistances(const CentroidDistancesRequest& r) {
  if (he_ == nullptr) {
    throw std::runtime_error("register an HE public key first");
  }
  std::vector<seal::Ciphertext> enc_query;
  enc_query.reserve(r.encrypted_query.size());
  for (const auto& bytes : r.encrypted_query) {
    enc_query.push_back(utils::LoadCiphertext(he_->context(), bytes));
  }

  api::CentroidShareStep step = service_.CentroidDistanceShares(*he_, enc_query);

  // The server's shares stay here for the next protocol steps.
  pending_.emplace(PendingQuery{
      .snapshot = std::move(step.snapshot),
      .centroid_distance_shares = std::move(step.table.server_shares),
      .labels = step.table.labels});

  CentroidDistancesResponse response;
  response.labels = std::move(step.table.labels);
  for (const seal::Ciphertext& ct : step.table.for_client) {
    response.ciphertexts.push_back(utils::SaveSeal(ct));
  }
  return response;
}

Response Server::HandleSelectClusters(const SelectClustersRequest& r) {
  if (mpc_link_ == nullptr) {
    throw std::runtime_error("server has no MPC link");
  }
  if (!pending_.has_value()) {
    throw std::runtime_error("no pending query: call CentroidDistances first");
  }
  const std::size_t rows = pending_->labels.size();
  if (r.nprobe == 0 || r.num_bins < r.nprobe || r.num_bins > rows) {
    throw std::invalid_argument("need 1 <= nprobe <= num_bins <= rows");
  }
  const std::size_t bits = he_->params().plain_bits;
  // Secure comparison needs every distance below 2^(bits-1) - 1.
  if (utils::MaxQuantizedDistance(service_.dims()) >=
      (std::uint64_t{1} << (bits - 1)) - 1) {
    throw std::invalid_argument("distances too large for secure comparison");
  }

  // Validated: answer first, then run the server's half once the response
  // is out, so a rejected request never leaves the client inside the MPC.
  after_response_ = [this, nprobe = r.nprobe, num_bins = r.num_bins, bits] {
    const mpc::SharedPairs mine{pending_->centroid_distance_shares,
                                pending_->labels};  // client's label share: 0
    mpc::Session& session = Mpc();
    mpc::SharedPairs winners =
        mpc::ApproxTopK(session, mine, nprobe, num_bins, {.bits = bits});
    // Open the selected labels to the client only.
    (void)mpc::RevealTo(session, winners.ids, mpc::kClientRank, bits);
    pending_->selected = std::move(winners);
  };
  return SelectClustersResponse{rows};
}

Response Server::Handle(const Request& request) {
  try {
    return std::visit(
        [&](const auto& r) -> Response {
          using T = std::decay_t<decltype(r)>;
          if constexpr (std::is_same_v<T, InfoRequest>) {
            return DatabaseInfo{.dims = service_.dims(),
                                .num_vectors = service_.num_vectors(),
                                .num_lists = service_.num_lists(),
                                .nprobe = service_.nprobe()};
          } else if constexpr (std::is_same_v<T, SearchRequest>) {
            return SearchResponse{service_.Search(r.query, r.k)};
          } else if constexpr (std::is_same_v<T, GetVectorsRequest>) {
            return GetVectorsResponse{service_.GetVectors(r.ids)};
          } else if constexpr (std::is_same_v<T, RegisterHeKeyRequest>) {
            he_ = std::make_unique<utils::HeServer>(
                utils::BfvParams{.poly_degree = r.poly_degree,
                                 .plain_bits = r.plain_bits},
                r.public_key);
            return RegisterHeKeyResponse{};
          } else if constexpr (std::is_same_v<T, CentroidDistancesRequest>) {
            return HandleCentroidDistances(r);
          } else if constexpr (std::is_same_v<T, SelectClustersRequest>) {
            return HandleSelectClusters(r);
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
