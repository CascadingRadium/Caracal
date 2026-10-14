#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "src/client/bucket_placement.hpp"
#include "src/client/he_client.hpp"
#include "src/client/pir_client.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/buckets.hpp"
#include "src/common/protocol/channel.hpp"
#include "src/common/protocol/messages.hpp"

namespace caracal::client {

// The client's half of the secret-shared centroid distance table (the
// result of private step 1). Row s is the list with shuffled ID labels[s].
struct CentroidShareTable {
  std::vector<std::uint32_t> labels;
  // The client's share of each row's squared distance, mod t. Added to the
  // server's share it gives the 8-bit quantized squared distance, +-2.
  std::vector<std::uint32_t> distance_shares;
  // Communication for this step.
  std::size_t bytes_sent = 0;
  std::size_t bytes_received = 0;
};

// The client's halves of the lists fetched by private step 3 (batch PIR),
// one per bucket, in bucket order. labels[b] is the label (shuffled list ID)
// whose list bucket b returned, or kNoLabel if no label was placed there and
// it returned the padding list (no real points). shares[b] added to the
// server's half mod 2^12 gives that list's packed values (laid out as
// Snapshot::pack_lists), +-1 per value.
struct FetchedLists {
  std::vector<std::uint32_t> labels;
  std::vector<std::vector<std::uint32_t>> shares;
  // Communication for this step.
  std::size_t bytes_sent = 0;
  std::size_t bytes_received = 0;
};

// FetchLists' default: buckets encoded, answered and decoded at once.
inline constexpr std::size_t kDefaultFetchParallelism = 4;

// Thrown when the server answers a request with an ErrorResponse.
class ServerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Asks a Server for data over a Channel. Each call sends one request and
// blocks until the server's response arrives.
//
// The client also owns its homomorphic-encryption instances, each created
// with a fresh key pair at construction: one for distances (BFV, Panther's
// parameters) and one per PIR layer (common::pir::PirHeParams). Only public
// keys ever leave it, in Hello.
//
// Private queries follow the lifecycle in messages.hpp: Hello, then
// BeginQuery / steps / EndQuery for each query, then Goodbye.
//
// Every call throws ServerError if the server reports an error, and
// ChannelClosed if the channel closes before the response arrives. Calls from
// several threads are safe; they are sent one at a time.
class Client {
 public:
  // `channel` must outlive the client. `mpc_link` is the client's end of the
  // link used for secure two-party computation (rank common::mpc::kClientRank);
  // without it, SelectClusters() throws. Generates the client's HE key pair
  // with `he_params` (Panther's defaults unless given). Throws
  // std::invalid_argument if the parameters are unsupported.
  explicit Client(common::protocol::Channel& channel,
                  std::shared_ptr<yacl::link::Context> mpc_link = nullptr,
                  common::he::BfvParams he_params = {});

  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  // The database's dimension, size, list count and nprobe.
  [[nodiscard]] common::protocol::DatabaseInfo Info();

  // API 1: IDs of the k nearest vectors to `query`, nearest first.
  [[nodiscard]] std::vector<std::uint32_t> Search(
      std::span<const std::float32_t> query, std::size_t k);

  // API 2: the vectors with the given IDs, in the same order.
  [[nodiscard]] std::vector<std::vector<std::float32_t>> GetVectors(
      std::span<const std::uint32_t> ids);

  // Asks the server to stop; returns once the server acknowledges.
  void Shutdown();

  // Opens a session. Asks for the public parameters (Info), sets up PIR for
  // that database, and sends the server this client's public keys: the
  // distance key, and per PIR layer the public key and the Galois keys the
  // server needs to expand selectors. Returns the database's info. Throws
  // ServerError if a session is already open or the database does not
  // support PIR.
  common::protocol::DatabaseInfo Hello();

  // Closes the session; the server drops the keys and any open query.
  void Goodbye();

  // Starts a query (the server takes a fresh shuffle) / ends it (the server
  // destroys the query's snapshot and shares). Throw ServerError out of
  // order (see messages.hpp).
  void BeginQuery();
  void EndQuery();

  // Private step 1 (Panther step 2) of the open query. Quantizes `query` to
  // 8 bits, encrypts each coordinate, and receives the client's half of the
  // secret-shared centroid distance table: decrypts the H2A ciphertexts to
  // inner-product shares and turns them into distance shares
  // (||q||^2 - 2 * share mod t, as in OpenPanther). Throws ServerError
  // outside a query, if the step already ran in it, or if the query has the
  // wrong dimension.
  [[nodiscard]] CentroidShareTable CentroidDistanceShares(
      std::span<const std::float32_t> query);

  // Private step 2 (Panther steps 3-4) on the query `table` came from: runs
  // ApproxTopK jointly with the server over the secret-shared distances
  // (num_bins bins, then down to nprobe) and returns the nprobe selected
  // labels (shuffled list IDs), opened to this client only. Throws
  // ServerError if the server rejects the request (then no joint computation
  // runs), std::logic_error without an MPC link.
  [[nodiscard]] std::vector<std::uint32_t> SelectClusters(
      const CentroidShareTable& table, std::size_t nprobe,
      std::size_t num_bins);

  // Private step 2 with the default parameters: the server's nprobe (from
  // Hello's Info) and one bin per row (num_bins = table.labels.size()), so
  // the first stage keeps every row. Throws std::logic_error before Hello;
  // otherwise as above.
  [[nodiscard]] std::vector<std::uint32_t> SelectClusters(
      const CentroidShareTable& table);

  // Private step 3 (Panther step 5) of the open query: fetches every list in
  // `labels` (the labels SelectClusters returned, at most nprobe) by batch
  // PIR, in one request. Places each label in a bucket of its own
  // (PlaceLabels) and sends one encoded selector per bucket: the label's
  // cell, or the bucket's padding cell. A pool of `parallelism` workers
  // encodes the selectors and later decodes the replies, and the server
  // answers them `parallelism` at a time (each side uses at most its
  // hardware threads). Returns this client's shares of the list each bucket
  // returned, in bucket order. Throws std::logic_error before Hello,
  // std::invalid_argument if parallelism is 0, labels repeat or there are
  // more than nprobe, std::out_of_range if a label >= num_lists,
  // std::runtime_error if the placement fails (about 2^-40), ServerError
  // before SelectClusters or if this query already fetched its lists.
  [[nodiscard]] FetchedLists FetchLists(
      std::span<const std::uint32_t> labels,
      std::size_t parallelism = kDefaultFetchParallelism);

  // Private steps 4-5 (Panther steps 6-8) on the lists `lists` came from:
  // the k nearest of all the fetched points to this query's vector, by
  // squared distance, nearest first; their IDs are opened to this client
  // only. The server answers with the H2A shares of its inner products with
  // the fetched points; then both run point_distances (step 6), ExactTopK
  // (step 7) and open the IDs (step 8). Padding points are dropped, so fewer
  // than k IDs come back only if fewer than k real points were fetched.
  // Distances carry H2A's +-2, so near-ties may be ordered either way.
  // Throws std::logic_error before Hello, without an MPC link or before
  // CentroidDistanceShares, ServerError if the server rejects the request
  // (k outside [1, fetched points], before FetchLists, or a second time in
  // the query).
  [[nodiscard]] std::vector<std::uint32_t> NearestPoints(
      const FetchedLists& lists, std::size_t k);

  // The whole private query: BeginQuery, CentroidDistanceShares,
  // SelectClusters with the defaults, FetchLists, NearestPoints, EndQuery.
  // Throws as those do.
  [[nodiscard]] std::vector<std::uint32_t> PrivateSearch(
      std::span<const std::float32_t> query, std::size_t k);

  // The PIR parameters of this session's buckets: num_elements is a
  // bucket's capacity, element_coeffs the length of one list in
  // FetchedLists. Throws std::logic_error before Hello.
  [[nodiscard]] const common::pir::PirParams& pir_params() const;

  // The client's HE instance for distances (holds the secret key).
  [[nodiscard]] HeClient& he() noexcept { return he_; }

 private:
  // Sends `request`, waits for the response, and returns it as a T.
  template <typename T>
  T Call(common::protocol::Request request);

  common::protocol::Channel& channel_;
  std::mutex mu_;  // one request in flight at a time
  HeClient he_;
  // PIR: an HE block per layer (made at construction), and the batch PIR
  // buckets and PIR client for the session's database (set by Hello).
  std::array<std::unique_ptr<HeClient>, 2> pir_he_;
  std::optional<common::pir::BucketLayout> buckets_;
  std::unique_ptr<PirClient> pir_;
  // The session's database info (set by Hello).
  std::optional<common::protocol::DatabaseInfo> info_;
  // The 8-bit quantized vector of the query in progress (set by
  // CentroidDistanceShares).
  std::vector<std::uint32_t> query8_;
  // MPC: the link, and the session over it, created at the first joint step
  // (session setup is itself joint; see common::mpc::Session).
  std::shared_ptr<yacl::link::Context> mpc_link_;
  std::unique_ptr<common::mpc::Session> mpc_;
};

}  // namespace caracal::client
