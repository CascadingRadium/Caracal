#include "src/server/query/query.hpp"

#include <cstdint>
#include <stdexcept>

#include "src/common/quant/quantizer.hpp"

namespace caracal::server::query {

EncryptedQuery ValidateEncryptedQuery(
    const IndexShape& shape, std::span<const seal::Ciphertext> enc_query,
    std::size_t plain_bits) {
  if (enc_query.size() != shape.dims) {
    throw std::invalid_argument("need one query ciphertext per dimension");
  }
  if (plain_bits < 2 || common::quant::MaxQuantizedDistance(shape.dims) >=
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

}  // namespace caracal::server::query
