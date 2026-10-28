#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>

#include "src/common/util/random.hpp"
#include "src/server/index/index.hpp"
#include "src/server/snapshot/snapshot.hpp"

namespace caracal::server::snapshot {

class IndexHandle {
 public:
  IndexHandle() = delete;
  IndexHandle(const IndexHandle&) = delete;
  IndexHandle& operator=(const IndexHandle&) = delete;
  IndexHandle(IndexHandle&&) noexcept = default;
  IndexHandle& operator=(IndexHandle&&) noexcept = default;
  explicit IndexHandle(const std::filesystem::path& path);

  [[nodiscard]] Snapshot NewSnapshot() const;

 private:
  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
};

}  // namespace caracal::server::snapshot
