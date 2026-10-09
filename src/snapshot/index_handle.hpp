#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>

#include "src/io/read_io.hpp"
#include "src/ivf/ivf_index.hpp"
#include "src/pir/seal_pir.hpp"
#include "src/snapshot/pir_layout.hpp"
#include "src/snapshot/snapshot.hpp"

namespace caracal::snapshot {

struct IndexHandleOptions {
  io::ReadMode read_mode = io::ReadMode::kMap;
  std::optional<std::uint64_t> seed = std::nullopt;
};

class IndexHandle {
 public:
  IndexHandle() = delete;
  IndexHandle(const IndexHandle&) = delete;
  IndexHandle& operator=(const IndexHandle&) = delete;
  explicit IndexHandle(const std::filesystem::path& path,
                       IndexHandleOptions options = {});
  IndexHandle(IndexHandle&&) noexcept = default;
  IndexHandle& operator=(IndexHandle&&) noexcept = default;

  [[nodiscard]] Snapshot NewSnapshot() const;
  [[nodiscard]] PirLayout pir_layout() const;
  [[nodiscard]] pir::PirParams pir_params() const;
  [[nodiscard]] const pir::PirDatabase& pir_database() const;

 private:
  struct PirStore {
    std::once_flag once;
    std::optional<pir::PirDatabase> db;
  };
  struct SeededRng {
    explicit SeededRng(std::uint64_t seed) : rng(seed) {}
    std::mutex mu;
    std::mt19937_64 rng;
  };
  std::shared_ptr<const index::Index> index_;
  std::shared_ptr<const QuantizedCentroids> quantized_;
  std::unique_ptr<SeededRng> seeded_;
  std::shared_ptr<PirStore> pir_ = std::make_shared<PirStore>();
};

}  // namespace caracal::snapshot
