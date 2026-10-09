#include "src/query/validate_query.hpp"

#include <cstdint>
#include <stdexcept>

#include "src/utils/quantize.hpp"

namespace caracal::query {

Query ValidateQuery(const IndexShape& shape,
                             std::span<const std::float32_t> query,
                             std::size_t nprobe, std::size_t k) {
  if (query.size() != shape.dims) {
    throw std::invalid_argument("query size must equal dims");
  }
  if (nprobe == 0 || nprobe > shape.num_lists) {
    throw std::invalid_argument("nprobe out of range");
  }
  if (k == 0) {
    throw std::invalid_argument("k must be > 0");
  }
  return Query(query, nprobe, k);
}

EncryptedQuery ValidateEncryptedQuery(
    const IndexShape& shape, std::span<const seal::Ciphertext> enc_query,
    std::size_t plain_bits) {
  if (enc_query.size() != shape.dims) {
    throw std::invalid_argument("need one query ciphertext per dimension");
  }
  // Secure comparison needs every distance below 2^(bits-1) - 1; that also
  // keeps them from wrapping mod t = 2^bits.
  if (plain_bits < 2 || utils::MaxQuantizedDistance(shape.dims) >=
                            (std::uint64_t{1} << (plain_bits - 1)) - 1) {
    throw std::invalid_argument("distances too large for secure comparison");
  }
  return EncryptedQuery(enc_query);
}

Selection ValidateSelection(std::size_t rows, std::size_t nprobe,
                                     std::size_t num_bins) {
  if (nprobe == 0 || num_bins < nprobe || num_bins > rows) {
    throw std::invalid_argument("need 1 <= nprobe <= num_bins <= rows");
  }
  return Selection(nprobe, num_bins);
}

}  // namespace caracal::query
