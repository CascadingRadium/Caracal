#include "src/server/snapshot/shuffle.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>

namespace caracal::server::snapshot {

std::vector<std::uint32_t> ShuffleWithinBuckets(
    const index::ListBuckets& buckets, common::util::AesCtrRng& rng) {
  const common::pir::BucketLayout& layout = buckets.layout();
  const std::size_t num_buckets = layout.num_buckets();
  std::vector<std::uint32_t> real_bucket(num_buckets);
  std::iota(real_bucket.begin(), real_bucket.end(), std::uint32_t{0});
  std::size_t large = 1;
  while (large < num_buckets &&
         layout.bucket_size(large) == layout.bucket_size(0)) {
    ++large;
  }
  std::shuffle(real_bucket.begin(), real_bucket.begin() + large, rng);
  std::shuffle(real_bucket.begin() + large, real_bucket.end(), rng);

  // INSECURE-POC: lists keep their bucket, so same-bucket ranks show.
  std::vector<std::uint32_t> shuffled_to_real(layout.num_lists());
  std::vector<std::uint32_t> lists;
  for (std::size_t fake = 0; fake < num_buckets; ++fake) {
    const auto real = buckets.lists(real_bucket[fake]);
    lists.assign(real.begin(), real.end());
    std::shuffle(lists.begin(), lists.end(), rng);
    for (std::size_t cell = 0; cell < lists.size(); ++cell) {
      shuffled_to_real[layout.label(fake, cell)] = lists[cell];
    }
  }
  return shuffled_to_real;
}

}  // namespace caracal::server::snapshot
