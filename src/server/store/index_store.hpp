#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>

#include "src/common/pir/buckets.hpp"
#include "src/common/quant/quantizer.hpp"

namespace caracal::server::store {

class IndexNotFound : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class IndexConflict : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct RebuildResult {
  std::size_t num_vectors;
  std::size_t num_lists;
  std::size_t num_buckets;
  common::pir::LayoutKind layout;
};

class IndexStore {
 public:
  explicit IndexStore(std::filesystem::path root,
                      std::optional<std::size_t> nprobe = std::nullopt);
  IndexStore(const IndexStore&) = delete;
  IndexStore& operator=(const IndexStore&) = delete;
  IndexStore(IndexStore&&) = delete;
  IndexStore& operator=(IndexStore&&) = delete;
  ~IndexStore();

  void Create(const std::string& name, common::pir::LayoutKind layout =
                                           common::pir::LayoutKind::kColoring);
  std::size_t Ingest(const std::string& name,
                     std::span<const std::float32_t> values, std::size_t dims);
  std::size_t Update(const std::string& name,
                     std::span<const std::uint64_t> ids,
                     std::span<const std::float32_t> values, std::size_t dims);
  std::size_t Remove(const std::string& name,
                     std::span<const std::uint64_t> ids);
  RebuildResult Rebuild(const std::string& name);
  void Delete(const std::string& name);
  [[nodiscard]] std::filesystem::path IndexFile(const std::string& name) const;
  [[nodiscard]] std::uint64_t Watch(const std::string& name,
                                    std::function<void()> on_change);
  void Unwatch(std::uint64_t token);

 private:
  struct Entry;
  struct Watcher {
    std::string name;
    std::function<void()> on_change;
  };
  [[nodiscard]] std::shared_ptr<Entry> Find(const std::string& name) const;
  std::size_t Mutate(Entry& entry, std::span<const std::uint64_t> ids,
                     std::span<const std::float32_t> values, std::size_t dims);
  void Notify(const std::string& name);
  std::filesystem::path root_;
  std::unique_ptr<const common::quant::Quantizer> quantizer_;
  std::optional<std::size_t> nprobe_;
  mutable std::mutex mu_;
  std::map<std::string, std::shared_ptr<Entry>> entries_;
  std::mutex watch_mu_;
  std::uint64_t next_watch_ = 0;
  std::map<std::uint64_t, Watcher> watchers_;
};

}  // namespace caracal::server::store
