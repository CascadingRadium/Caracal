#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include "src/index/index.hpp"
#include "src/snapshot/snapshot.hpp"
#include "src/utils/random.hpp"

namespace caracal::snapshot {

struct IndexHandleOptions {
  std::optional<std::uint64_t> seed = std::nullopt;
};

class IndexHandle {
 public:
  IndexHandle() = delete;
  IndexHandle(const IndexHandle&) = delete;
  IndexHandle& operator=(const IndexHandle&) = delete;
  IndexHandle(IndexHandle&&) noexcept = default;
  IndexHandle& operator=(IndexHandle&&) noexcept = default;

  explicit IndexHandle(const std::filesystem::path& path,
                       IndexHandleOptions options = {});
  [[nodiscard]] Snapshot NewSnapshot() const;

 private:
  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::unique_ptr<utils::SeededRng> seeded_;
};

}  // namespace caracal::snapshot
