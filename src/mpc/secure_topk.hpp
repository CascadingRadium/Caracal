// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/mpc/session.hpp"

// Secure selection over secret-shared (value, id) pairs: bin minimum and
// approximate top-k, as in SANNS / Panther / OpenPanther. Generic over what
// the values are, so the same code selects nearest centroids now and nearest
// points in the list scan later.
namespace caracal::mpc {

// One party's additive shares, mod 2^bits, of a list of (value, id) pairs:
// value_i = mine.values[i] + theirs.values[i] (mod 2^bits), same for ids.
struct SharedPairs {
  std::vector<std::uint32_t> values;
  std::vector<std::uint32_t> ids;
};

struct SecureMinOptions {
  // Share bit width. Every value must be < 2^(bits-1) - 1, so differences of
  // two values never wrap and padding (2^(bits-1) - 1) always loses.
  std::size_t bits = 24;
  // Cheetah comparison radix, 1..4 (OpenPanther's demo uses 5 with its own
  // fork; SPU's CompareProtocol allows 1..4).
  std::size_t compare_radix = 4;
};

// Secure bin minimum (OpenPanther BatchMinProtocol::ComputeWithIndex).
// Item i goes to bin i % num_bins. Within each bin a tournament runs: for
// each pair (a, b) both parties subtract locally, the sign of a - b is found
// with Cheetah's OT-based millionaire comparison (MSB of a shared value), and
// an OT multiplexer keeps the smaller value and its id. log2(bin size)
// rounds, all bins in parallel.
//
// Both parties call this with their own shares and the same num_bins.
// Returns this party's shares of each bin's (min value, its id), bin order.
// Throws std::invalid_argument if values and ids differ in length, are
// empty, num_bins is 0 or exceeds the item count, or bits is outside [2, 31].
[[nodiscard]] SharedPairs SecureBinMin(Session& session,
                                       const SharedPairs& mine,
                                       std::size_t num_bins,
                                       const SecureMinOptions& options = {});

// Approximate top-k smallest (SANNS / Panther ApproxTopK). Stage 1 is
// SecureBinMin into num_bins bins. Panther then runs an exact top-k
// (garbled-circuit selection network) over those num_bins minima; that is not
// implemented yet, and a second SecureBinMin from num_bins down to k stands in
// for it. Returns this party's shares of k (value, id) pairs.
// Throws std::invalid_argument if k is 0, num_bins < k, or num_bins exceeds
// the item count.
[[nodiscard]] SharedPairs ApproxTopK(Session& session, const SharedPairs& mine,
                                     std::size_t k, std::size_t num_bins,
                                     const SecureMinOptions& options = {});

// Opens shared values to `receiver_rank` only: the other party sends its
// shares over the session's link, and the receiver returns the
// reconstructed values mod 2^bits. The sender returns an empty vector.
[[nodiscard]] std::vector<std::uint32_t> RevealTo(
    Session& session, std::span<const std::uint32_t> shares,
    std::size_t receiver_rank, std::size_t bits = 24);

}  // namespace caracal::mpc
