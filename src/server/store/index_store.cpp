#include "src/server/store/index_store.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/common/pir/pack_layout.hpp"
#include "src/server/index/import.hpp"
#include "src/server/index/io/index_write.hpp"
#include "src/server/index/kmeans.hpp"
#include "src/server/index/list_buckets.hpp"

namespace caracal::server::store {

namespace {

constexpr std::size_t kMaxNameLength = 64;
constexpr std::size_t kRebuildIterations = 10;
constexpr const char* kDataFile = "data/vectors.fvecs";
constexpr const char* kMutationFile = "data/mutations.log";
constexpr const char* kIndexFile = "index/index.bin";
constexpr const char* kIndexTemp = "index/index.bin.tmp";
constexpr const char* kLayoutFile = "layout";
constexpr const char* kLayoutTemp = "layout.tmp";

bool ValidName(const std::string& name) {
  if (name.empty() || name.size() > kMaxNameLength) {
    return false;
  }
  for (const char c : name) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok) {
      return false;
    }
  }
  return true;
}

void CheckName(const std::string& name) {
  if (!ValidName(name)) {
    throw std::invalid_argument(
        "index name must be 1 to 64 characters from [A-Za-z0-9_-]");
  }
}

std::uint64_t RecordBytes(std::size_t dims) {
  return sizeof(std::int32_t) + dims * sizeof(std::float32_t);
}

[[noreturn]] void FailErrno(const std::string& what,
                            const std::filesystem::path& path) {
  throw std::system_error(errno, std::generic_category(),
                          what + " " + path.string());
}

void Append(int fd, std::uint64_t start, std::span<const std::uint8_t> bytes,
            const std::filesystem::path& path) {
  std::uint64_t written = 0;
  while (written < bytes.size()) {
    const ssize_t done =
        ::pwrite(fd, bytes.data() + written, bytes.size() - written,
                 static_cast<off_t>(start + written));
    if (done < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      (void)::ftruncate(fd, static_cast<off_t>(start));
      errno = err;
      FailErrno("cannot append to", path);
    }
    written += static_cast<std::uint64_t>(done);
  }
  if (::fdatasync(fd) != 0) {
    const int err = errno;
    (void)::ftruncate(fd, static_cast<off_t>(start));
    errno = err;
    FailErrno("cannot sync", path);
  }
}

void Sync(const std::filesystem::path& path, int flags) {
  const int fd = ::open(path.c_str(), flags | O_CLOEXEC);
  if (fd < 0) {
    FailErrno("cannot open", path);
  }
  const int rc = ::fsync(fd);
  ::close(fd);
  if (rc != 0) {
    FailErrno("cannot fsync", path);
  }
}

void WriteLayout(const std::filesystem::path& dir,
                 common::pir::LayoutKind layout) {
  const auto temp = dir / kLayoutTemp;
  {
    std::ofstream out(temp, std::ios::trunc);
    out << common::pir::LayoutName(layout) << '\n';
    out.flush();
    if (!out) {
      throw std::runtime_error("IndexStore: cannot write " + temp.string());
    }
  }
  Sync(temp, O_RDONLY);
  std::filesystem::rename(temp, dir / kLayoutFile);
  Sync(dir, O_RDONLY | O_DIRECTORY);
}

common::pir::LayoutKind ReadLayout(const std::filesystem::path& dir) {
  std::ifstream in(dir / kLayoutFile);
  if (!in) {
    return common::pir::LayoutKind::kColoring;
  }
  std::string name;
  in >> name;
  return common::pir::ParseLayout(name);
}

class BusyGuard {
 public:
  explicit BusyGuard(std::atomic<bool>& busy) : busy_(busy) {}
  BusyGuard(const BusyGuard&) = delete;
  BusyGuard& operator=(const BusyGuard&) = delete;
  ~BusyGuard() { busy_.store(false, std::memory_order_release); }

 private:
  std::atomic<bool>& busy_;
};

}  // namespace

struct IndexStore::Entry {
  Entry(std::string name, std::filesystem::path dir)
      : name(std::move(name)), dir(std::move(dir)) {}
  Entry(const Entry&) = delete;
  Entry& operator=(const Entry&) = delete;
  ~Entry() {
    if (data_fd >= 0) {
      ::close(data_fd);
    }
    if (mutation_fd >= 0) {
      ::close(mutation_fd);
    }
  }

  void Open() {
    const auto path = dir / kDataFile;
    data_fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (data_fd < 0) {
      FailErrno("cannot open", path);
    }
    const auto mutations = dir / kMutationFile;
    mutation_fd = ::open(mutations.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (mutation_fd < 0) {
      FailErrno("cannot open", mutations);
    }
  }
  std::string name;
  std::filesystem::path dir;
  std::mutex append_mu;
  int data_fd = -1;
  int mutation_fd = -1;
  std::size_t dims = 0;
  common::pir::LayoutKind layout = common::pir::LayoutKind::kColoring;
  std::atomic<std::uint64_t> committed{0};
  std::atomic<std::uint64_t> mutations_committed{0};
  std::atomic<bool> busy{false};
};

IndexStore::IndexStore(std::filesystem::path root,
                       std::optional<std::size_t> nprobe)
    : root_(std::move(root)),
      quantizer_(common::quant::MakeQuantizer()),
      nprobe_(nprobe) {
  std::filesystem::create_directories(root_);
  for (const auto& item : std::filesystem::directory_iterator(root_)) {
    const std::string name = item.path().filename().string();
    if (!item.is_directory() || !ValidName(name)) {
      continue;
    }
    auto entry = std::make_shared<Entry>(name, item.path());
    std::filesystem::create_directories(entry->dir / "data");
    std::filesystem::create_directories(entry->dir / "index");
    std::filesystem::remove(entry->dir / kIndexTemp);
    std::filesystem::remove(entry->dir / kLayoutTemp);
    entry->layout = ReadLayout(entry->dir);
    entry->Open();
    struct stat st {};
    if (::fstat(entry->data_fd, &st) != 0) {
      FailErrno("cannot stat", entry->dir / kDataFile);
    }
    const auto size = static_cast<std::uint64_t>(st.st_size);
    std::uint64_t whole = 0;
    std::int32_t d = 0;
    if (size >= sizeof(d)) {
      if (::pread(entry->data_fd, &d, sizeof(d), 0) !=
          static_cast<ssize_t>(sizeof(d))) {
        FailErrno("cannot read", entry->dir / kDataFile);
      }
      if (d <= 0 || static_cast<std::size_t>(d) > common::pir::kMaxDims) {
        throw std::runtime_error("IndexStore: bad dimension in " +
                                 (entry->dir / kDataFile).string());
      }
      const std::uint64_t record = RecordBytes(static_cast<std::size_t>(d));
      whole = size / record * record;
    }
    if (whole != size &&
        ::ftruncate(entry->data_fd, static_cast<off_t>(whole)) != 0) {
      FailErrno("cannot truncate", entry->dir / kDataFile);
    }
    entry->dims = whole == 0 ? 0 : static_cast<std::size_t>(d);
    entry->committed.store(whole);
    struct stat mutations {};
    if (::fstat(entry->mutation_fd, &mutations) != 0) {
      FailErrno("cannot stat", entry->dir / kMutationFile);
    }
    entry->mutations_committed.store(
        static_cast<std::uint64_t>(mutations.st_size));
    entries_.emplace(name, std::move(entry));
  }
}

IndexStore::~IndexStore() = default;

void IndexStore::Create(const std::string& name,
                        common::pir::LayoutKind layout) {
  CheckName(name);
  const std::lock_guard lock(mu_);
  if (entries_.contains(name)) {
    throw IndexConflict("index " + name + " already exists");
  }
  auto entry = std::make_shared<Entry>(name, root_ / name);
  std::filesystem::create_directories(entry->dir / "data");
  std::filesystem::create_directories(entry->dir / "index");
  WriteLayout(entry->dir, layout);
  entry->layout = layout;
  entry->Open();
  entries_.emplace(name, std::move(entry));
}

std::size_t IndexStore::Ingest(const std::string& name,
                               std::span<const std::float32_t> values,
                               std::size_t dims) {
  const std::shared_ptr<Entry> entry = Find(name);
  if (dims == 0 || dims > common::pir::kMaxDims) {
    throw std::invalid_argument("dims must be between 1 and " +
                                std::to_string(common::pir::kMaxDims));
  }
  if (values.empty() || values.size() % dims != 0) {
    throw std::invalid_argument(
        "vectors must hold a positive whole number of dims-long rows");
  }
  for (const std::float32_t v : values) {
    // The quantizer maps 0..1 to 0..255 and would silently clamp the rest.
    if (!(v >= 0.0F32 && v <= 1.0F32)) {
      throw std::invalid_argument("vector values must be between 0 and 1");
    }
  }
  const std::size_t rows = values.size() / dims;
  const std::uint64_t record = RecordBytes(dims);
  std::vector<std::uint8_t> bytes(rows * record);
  const auto d = static_cast<std::int32_t>(dims);
  for (std::size_t r = 0; r < rows; ++r) {
    std::uint8_t* at = bytes.data() + r * record;
    std::memcpy(at, &d, sizeof(d));
    std::memcpy(at + sizeof(d), values.data() + r * dims,
                dims * sizeof(std::float32_t));
  }

  const std::lock_guard lock(entry->append_mu);
  if (entry->dims != 0 && entry->dims != dims) {
    throw std::invalid_argument("index " + name + " holds " +
                                std::to_string(entry->dims) +
                                "-dimensional vectors");
  }
  const std::uint64_t start = entry->committed.load(std::memory_order_relaxed);
  Append(entry->data_fd, start, bytes, entry->dir / kDataFile);
  entry->dims = dims;
  const std::uint64_t end = start + bytes.size();
  entry->committed.store(end, std::memory_order_release);
  return end / record;
}

std::size_t IndexStore::Update(const std::string& name,
                               std::span<const std::uint64_t> ids,
                               std::span<const std::float32_t> values,
                               std::size_t dims) {
  const std::shared_ptr<Entry> entry = Find(name);
  if (ids.empty()) {
    throw std::invalid_argument("update needs ids");
  }
  if (dims == 0 || values.size() != ids.size() * dims) {
    throw std::invalid_argument("update needs one dims-long vector per id");
  }
  for (const std::float32_t v : values) {
    if (!(v >= 0.0F32 && v <= 1.0F32)) {
      throw std::invalid_argument("vector values must be between 0 and 1");
    }
  }
  return Mutate(*entry, ids, values, dims);
}

std::size_t IndexStore::Remove(const std::string& name,
                               std::span<const std::uint64_t> ids) {
  const std::shared_ptr<Entry> entry = Find(name);
  if (ids.empty()) {
    throw std::invalid_argument("delete needs ids");
  }
  return Mutate(*entry, ids, {}, 0);
}

std::size_t IndexStore::Mutate(Entry& entry, std::span<const std::uint64_t> ids,
                               std::span<const std::float32_t> values,
                               std::size_t dims) {
  const std::size_t record =
      index::kMutationHeaderBytes + dims * sizeof(std::float32_t);
  const auto op = static_cast<std::uint32_t>(
      values.empty() ? index::Mutation::kDelete : index::Mutation::kUpdate);
  const std::lock_guard lock(entry.append_mu);
  if (dims != 0 && entry.dims != 0 && entry.dims != dims) {
    throw std::invalid_argument("index " + entry.name + " holds " +
                                std::to_string(entry.dims) +
                                "-dimensional vectors");
  }
  const std::uint64_t rows =
      entry.dims == 0 ? 0
                      : entry.committed.load(std::memory_order_relaxed) /
                            RecordBytes(entry.dims);
  for (const std::uint64_t id : ids) {
    if (id >= rows) {
      throw std::invalid_argument("vector ID " + std::to_string(id) +
                                  " is not in index " + entry.name);
    }
  }
  std::vector<std::uint8_t> bytes(ids.size() * record);
  for (std::size_t r = 0; r < ids.size(); ++r) {
    std::uint8_t* at = bytes.data() + r * record;
    const auto id = static_cast<std::uint32_t>(ids[r]);
    std::memcpy(at, &op, sizeof(op));
    std::memcpy(at + sizeof(op), &id, sizeof(id));
    if (dims != 0) {
      std::memcpy(at + index::kMutationHeaderBytes, values.data() + r * dims,
                  dims * sizeof(std::float32_t));
    }
  }
  const std::uint64_t start =
      entry.mutations_committed.load(std::memory_order_relaxed);
  Append(entry.mutation_fd, start, bytes, entry.dir / kMutationFile);
  entry.mutations_committed.store(start + bytes.size(),
                                  std::memory_order_release);
  return ids.size();
}

RebuildResult IndexStore::Rebuild(const std::string& name) {
  const std::shared_ptr<Entry> entry = Find(name);
  bool idle = false;
  if (!entry->busy.compare_exchange_strong(idle, true,
                                           std::memory_order_acq_rel)) {
    throw IndexConflict("index " + name + " is being rebuilt or deleted");
  }
  const BusyGuard guard(entry->busy);
  std::uint64_t end = 0;
  std::uint64_t mutations_end = 0;
  {
    const std::lock_guard lock(entry->append_mu);
    end = entry->committed.load(std::memory_order_acquire);
    mutations_end = entry->mutations_committed.load(std::memory_order_acquire);
  }
  if (end == 0) {
    throw std::invalid_argument("index " + name + " has no vectors");
  }
  const index::Corpus corpus = index::Import(
      entry->dir / kDataFile, end, entry->dir / kMutationFile, mutations_end);
  const auto clusters =
      index::KMeans({.num_clusters = index::DefaultNumLists(
                         corpus.live_ids().size(), corpus.dims()),
                     .max_iterations = kRebuildIterations})
          .fit(corpus);
  const auto temp = entry->dir / kIndexTemp;
  std::optional<index::ListBuckets> buckets;
  if (entry->layout == common::pir::LayoutKind::kColoring) {
    buckets.emplace(index::AssignBuckets(clusters, {.nprobe = nprobe_}));
  }
  index::WriteIndex(temp, clusters, buckets, corpus, *quantizer_);
  Sync(temp, O_RDONLY);
  std::filesystem::rename(temp, entry->dir / kIndexFile);
  Sync(entry->dir / "index", O_RDONLY | O_DIRECTORY);
  Notify(name);
  return {
      .num_vectors = corpus.live_ids().size(),
      .num_lists = clusters.size(),
      .num_buckets = buckets.has_value() ? buckets->layout().num_buckets() : 0,
      .layout = entry->layout};
}

void IndexStore::Delete(const std::string& name) {
  std::shared_ptr<Entry> entry;
  {
    const std::lock_guard lock(mu_);
    CheckName(name);
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
      throw IndexNotFound("no index named " + name);
    }
    bool idle = false;
    if (!it->second->busy.compare_exchange_strong(idle, true,
                                                  std::memory_order_acq_rel)) {
      throw IndexConflict("index " + name + " is being rebuilt or deleted");
    }
    entry = std::move(it->second);
    entries_.erase(it);
  }
  std::filesystem::remove_all(entry->dir);
  Notify(name);
}

std::filesystem::path IndexStore::IndexFile(const std::string& name) const {
  const std::shared_ptr<Entry> entry = Find(name);
  auto path = entry->dir / kIndexFile;
  if (!std::filesystem::exists(path)) {
    throw IndexNotFound("index " + name + " has not been built yet");
  }
  return path;
}

std::uint64_t IndexStore::Watch(const std::string& name,
                                std::function<void()> on_change) {
  const std::lock_guard lock(watch_mu_);
  const std::uint64_t token = next_watch_++;
  watchers_.emplace(token, Watcher{name, std::move(on_change)});
  return token;
}

void IndexStore::Unwatch(std::uint64_t token) {
  const std::lock_guard lock(watch_mu_);
  watchers_.erase(token);
}

void IndexStore::Notify(const std::string& name) {
  const std::lock_guard lock(watch_mu_);
  for (const auto& [token, watcher] : watchers_) {
    if (watcher.name == name) {
      watcher.on_change();
    }
  }
}

std::shared_ptr<IndexStore::Entry> IndexStore::Find(
    const std::string& name) const {
  CheckName(name);
  const std::lock_guard lock(mu_);
  const auto it = entries_.find(name);
  if (it == entries_.end()) {
    throw IndexNotFound("no index named " + name);
  }
  return it->second;
}

}  // namespace caracal::server::store
