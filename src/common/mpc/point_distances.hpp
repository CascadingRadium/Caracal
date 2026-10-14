#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/common/mpc/secure_topk.hpp"
#include "src/common/mpc/session.hpp"

// Panther step 6: from both parties' PIR shares of the fetched points to
// shares of every point's squared distance to the client's query and of its
// ID, ready for SecureTopK::ExactTopK (step 7).
//
// Input, per party: its PIR2A shares of the fetched lists, concatenated
// (common::pir pack layout: per point `dims` coordinates, 3 ID bytes, 3 norm
// bytes; each byte b stored as 4b + 1). Client share + server share =
// 4b + 1 +- 1 (mod 2^12) per value.
//
// Per value, with b the byte:
//  1. Unpad (1-out-of-4 OT, server sends). The carry out of the two low bits
//     becomes arithmetic shares, so x_c + x_s = b (mod 2^10) exactly: the
//     PIR2A error is gone (Panther 7.2, "fixing last level error"). The
//     server's half is its share's high bits minus a mask r it draws before
//     any message, so it is known up front; the client receives r + carry,
//     which is uniform.
//  2. Split each half at bit 9: x = 2^9 m + low. Since b < 2^9,
//     b = low_c + low_s - 2^9 (m_c xor m_s) over the integers (Panther 7.2's
//     extension with a known MSB).
//  3. Wrap products (correlated OT, client sends): shares of
//     weight * (m_c xor m_s), with weight q_i for coordinate i and 1 for the
//     ID and norm bytes. The server receives only OT outputs, which are
//     uniformly masked; the client, as OT sender, receives nothing.
//  4. Local: <q, p> = <q, low_c> + <q, low_s> - 2^9 <q, m_c xor m_s>. The
//     client computes the first term; the second is the server's HE inner
//     product (the client's encrypted query times low_s), already
//     secret-shared by H2A before this runs (Panther 7.3.2). ID and norm are
//     rebuilt from their bytes. Then
//       distance = ||q||^2 - 2 <q, p> + ||p||^2 + kDistanceOffset (mod 2^24).
//     H2A's +-1 makes it +-2; the offset keeps an exact match (distance 0)
//     from wrapping to 2^24 - 2.
//
// Both parties must run with the same dims and number of values.
namespace caracal::common::mpc {

inline constexpr std::uint32_t kDistanceOffset = 2;

// The server's half of steps 1-2, made locally before any message.
struct ServerPointShares {
  std::size_t dims = 0;
  // 4 OT messages per value (r + carry for each client low-bit pattern).
  std::vector<std::uint32_t> messages;
  // low_s and m_s per value.
  std::vector<std::uint32_t> low;
  std::vector<std::uint32_t> msb;
  // low_s of the coordinates only, num_points x dims, row-major: the rows the
  // server's HE inner products take.
  std::vector<std::uint32_t> coordinate_rows;
};

class PointDistances {
 public:
  // Throws std::invalid_argument if dims is 0.
  PointDistances(Session& session, std::size_t dims);

  // Server, local: draws fresh masks and splits its PIR shares. Throws
  // std::invalid_argument if the shares are not whole points.
  [[nodiscard]] static ServerPointShares PrepareServer(
      std::span<const std::uint32_t> pir_shares, std::size_t dims);

  // Client half of steps 1-4. `query` is the 8-bit quantized query (dims
  // values), `inner_products` the client's H2A shares of <q, low_s>, one per
  // point. Returns shares mod 2^24 of each point's offset distance and ID.
  [[nodiscard]] SharedPairs Client(
      std::span<const std::uint32_t> pir_shares,
      std::span<const std::uint32_t> query,
      std::span<const std::uint32_t> inner_products);

  // Server half, after PrepareServer: `inner_products` are the server's H2A
  // shares.
  [[nodiscard]] SharedPairs Server(
      const ServerPointShares& prepared,
      std::span<const std::uint32_t> inner_products);

 private:
  Session& session_;
  std::size_t dims_;
};

}  // namespace caracal::common::mpc
