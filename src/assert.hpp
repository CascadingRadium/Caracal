#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdfloat>
#include <type_traits>
#include <variant>

#include "seal/modulus.h"
#include "src/client/client.hpp"
#include "src/common/he/bfv.hpp"
#include "src/common/mpc/secure_topk.hpp"
#include "src/common/mpc/session.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/pir/pir_params.hpp"
#include "src/common/protocol/messages.hpp"
#include "src/common/util/quantize.hpp"
#include "src/common/util/random.hpp"

#ifndef _OPENMP
#error "Caracal requires OpenMP: build with -fopenmp (CARACAL_COPTS)"
#endif

namespace caracal::asserts {

using common::he::BfvParams;
using common::mpc::kClientRank;
using common::mpc::kDefaultShareBits;
using common::mpc::kServerRank;
using common::mpc::SecureTopKOptions;
using common::pir::kIdBytes;
using common::pir::kMaxDims;
using common::pir::kNormLimit;
using common::pir::kPadBits;
using common::pir::kPaddingId;
using common::pir::kPadPattern;
using common::pir::kPirLayer0ModulusBits;
using common::pir::kPirLayer1ModulusBits;
using common::pir::kPirPlainBits;
using common::pir::kPirPlainModulus;
using common::pir::kPirPolyDegree;
using common::pir::kUnpaddedBits;
using common::util::kQuantMax;
using common::util::MaxQuantizedDistance;
namespace protocol = common::protocol;

inline constexpr std::uint64_t kCompareLimit =
    (std::uint64_t{1} << (kDefaultShareBits - 1)) - 1;
inline constexpr int kPirMaxModulusBits =
    seal::CoeffModulus::MaxBitCount(kPirPolyDegree);

constexpr int TotalBits(const std::array<int, 3>& primes) {
  return std::accumulate(primes.begin(), primes.end(), 0);
}

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(std::float32_t) == 4);
static_assert(sizeof(std::uint32_t) == 4);
static_assert(sizeof(std::size_t) == 8);
static_assert(sizeof(unsigned __int128) == 16);

static_assert(kClientRank + kServerRank == 1);

static_assert(kQuantMax == 255);
static_assert(MaxQuantizedDistance(0) == 0);
static_assert(MaxQuantizedDistance(1) == 65'025);
static_assert(MaxQuantizedDistance(128) == 8'323'200);

static_assert(kDefaultShareBits >= 2 && kDefaultShareBits <= 31);
static_assert(BfvParams{}.plain_bits == kDefaultShareBits);
static_assert(SecureTopKOptions{}.compare_radix >= 1 &&
              SecureTopKOptions{}.compare_radix <= 4);
static_assert(MaxQuantizedDistance(128) < kCompareLimit);
static_assert(MaxQuantizedDistance(96) < kCompareLimit &&
              MaxQuantizedDistance(50) < kCompareLimit);
static_assert(MaxQuantizedDistance(129) < kCompareLimit &&
              MaxQuantizedDistance(130) >= kCompareLimit);
static_assert(kCompareLimit < (std::uint64_t{1} << kDefaultShareBits) - 1);

static_assert(BfvParams{}.poly_degree == 2048);
static_assert(seal::CoeffModulus::MaxBitCount(2048) == 54);

static_assert(kPirPolyDegree == 4096);
static_assert(TotalBits(kPirLayer0ModulusBits) <= kPirMaxModulusBits);
static_assert(TotalBits(kPirLayer1ModulusBits) <= kPirMaxModulusBits);
static_assert(static_cast<int>(kPirPlainBits) < kPirLayer0ModulusBits[0] &&
              kPirLayer0ModulusBits[0] <= 32);

static_assert(kQuantMax < kPirPlainModulus && 0xFF < kPirPlainModulus);
static_assert(kIdBytes <= 4);
static_assert(10'000'000 < kPaddingId);
static_assert(MaxQuantizedDistance(128) < kNormLimit);
static_assert(MaxQuantizedDistance(258) < kNormLimit &&
              MaxQuantizedDistance(259) >= kNormLimit);
static_assert(kMaxDims == 4090);
static_assert(kUnpaddedBits == 10 && kPadPattern == 1 && kPadBits == 2);
static_assert(8 + 1 < kUnpaddedBits);
static_assert(((0xFFU << kPadBits) | kPadPattern) + 1 < kPirPlainModulus);

static_assert(
    std::is_same_v<
        protocol::Request,
        std::variant<
            protocol::InfoRequest, protocol::SearchRequest,
            protocol::GetVectorsRequest, protocol::ShutdownRequest,
            protocol::HelloRequest, protocol::GoodbyeRequest,
            protocol::BeginQueryRequest, protocol::EndQueryRequest,
            protocol::CentroidDistancesRequest, protocol::SelectClustersRequest,
            protocol::FetchListsRequest, protocol::NearestPointsRequest>>);

static_assert(client::kDefaultFetchParallelism >= 1);
static_assert(std::uniform_random_bit_generator<common::util::AesCtrRng>);

}  // namespace caracal::asserts
