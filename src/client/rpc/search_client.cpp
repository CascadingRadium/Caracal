#include "src/client/rpc/search_client.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <future>
#include <utility>

#include "src/client/client.hpp"
#include "src/client/rpc/remote_server.hpp"
#include "src/common/pir/pack_layout.hpp"
#include "src/common/protocol/messages.hpp"

namespace caracal::client::rpc {

enum class JobState { kQueued, kRunning, kCancelled };

struct SearchClient::Job {
  std::string index;
  std::vector<std::float32_t> vector;
  std::size_t k;
  std::promise<std::vector<std::uint32_t>> result;
  JobState state = JobState::kQueued;
};

struct SearchClient::Warm {
  Warm(const std::string& address, std::string name, std::uint64_t id,
       std::function<void()> on_changed)
      : index(std::move(name)),
        id(id),
        remote(address, index, std::move(on_changed)),
        client(remote.channel(), remote.mpc_link()),
        info(client.Hello()) {
    const std::vector<std::float32_t> zero(info.dims);
    (void)client.PrivateSearch(zero, 1);
  }
  Warm(const Warm&) = delete;
  Warm& operator=(const Warm&) = delete;
  ~Warm() = default;

  std::string index;
  std::uint64_t id;
  RemoteServer remote;
  caracal::client::Client client;
  common::protocol::DatabaseInfo info;
};

SearchClient::SearchClient(std::string server_address,
                           std::chrono::milliseconds queue_timeout)
    : address_(std::move(server_address)),
      queue_timeout_(queue_timeout),
      worker_([this] { Work(); }) {}

SearchClient::~SearchClient() {
  {
    const std::lock_guard lock(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
  worker_.join();
  for (const auto& job : queue_) {
    if (job->state == JobState::kQueued) {
      job->result.set_exception(std::make_exception_ptr(
          std::runtime_error("the search client is shutting down")));
    }
  }
}

std::vector<std::uint32_t> SearchClient::Search(
    const std::string& index, std::span<const std::float32_t> vector,
    std::size_t k) {
  auto job = std::make_shared<Job>();
  job->index = index;
  job->vector.assign(vector.begin(), vector.end());
  job->k = k;
  std::future<std::vector<std::uint32_t>> result = job->result.get_future();
  {
    const std::lock_guard lock(mu_);
    queue_.push_back(job);
  }
  cv_.notify_all();
  if (result.wait_for(queue_timeout_) == std::future_status::timeout) {
    const std::lock_guard lock(mu_);
    if (job->state == JobState::kQueued) {
      job->state = JobState::kCancelled;
      throw QueueTimeout("the search waited too long for its turn");
    }
  }
  return result.get();
}

std::unique_ptr<SearchClient::Warm> SearchClient::Open(
    const std::string& index) {
  std::uint64_t id = 0;
  {
    const std::lock_guard lock(mu_);
    id = ++next_id_;
    current_id_ = id;
  }
  const auto start = std::chrono::steady_clock::now();
  auto warm = std::make_unique<Warm>(address_, index, id,
                                     [this, id] { OnIndexChanged(id); });
  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - start;
  std::fprintf(stderr, "caracal: session on %s ready in %.2f s\n",
               index.c_str(), took.count());
  return warm;
}

void SearchClient::OnIndexChanged(std::uint64_t id) {
  {
    const std::lock_guard lock(mu_);
    if (id != current_id_) {
      return;
    }
    changed_ = true;
  }
  cv_.notify_all();
}

void SearchClient::Refresh() {
  const auto start = std::chrono::steady_clock::now();
  try {
    current_->info = current_->client.Hello();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "caracal: session on %s dropped: %s\n",
                 current_->index.c_str(), e.what());
    {
      const std::lock_guard lock(mu_);
      current_id_ = 0;
    }
    current_.reset();
    return;
  }
  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - start;
  std::fprintf(stderr, "caracal: session on %s re-keyed in %.2f s\n",
               current_->index.c_str(), took.count());
}

void SearchClient::Work() {
  while (true) {
    std::shared_ptr<Job> job;
    std::unique_ptr<Warm> retired;
    bool refresh = false;
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [this] {
        return stopping_ || drop_current_ ||
               (changed_ && current_ != nullptr) || !queue_.empty();
      });
      if (stopping_) {
        lock.unlock();
        current_.reset();
        return;
      }
      if (drop_current_) {
        drop_current_ = false;
        changed_ = false;
        retired = std::move(current_);
        current_id_ = 0;
      } else if (changed_ && current_ != nullptr) {
        changed_ = false;
        refresh = true;
      } else {
        job = queue_.front();
        queue_.pop_front();
        if (job->state == JobState::kCancelled) {
          continue;
        }
        job->state = JobState::kRunning;
      }
    }
    if (retired != nullptr) {
      retired.reset();
      continue;
    }
    if (refresh) {
      Refresh();
      continue;
    }
    Run(*job);
  }
}

void SearchClient::Run(Job& job) {
  try {
    if (current_ == nullptr || current_->index != job.index) {
      {
        const std::lock_guard lock(mu_);
        changed_ = false;
        drop_current_ = false;
        current_id_ = 0;
      }
      current_.reset();
      current_ = Open(job.index);
    }
    const common::protocol::DatabaseInfo& info = current_->info;
    if (job.vector.size() != info.dims) {
      throw std::invalid_argument("vector must have " +
                                  std::to_string(info.dims) + " dimensions");
    }
    if (!std::ranges::all_of(
            job.vector,
            [](std::float32_t v) { return v >= 0.0F32 && v <= 1.0F32; })) {
      throw std::invalid_argument("vector values must be between 0 and 1");
    }
    // The server can rank only the points one search fetches: one list per
    // bucket, padded to the longest.
    const std::size_t fetched =
        info.num_buckets *
        (info.pir_element_size / common::pir::PackedPointValues(info.dims));
    const std::size_t max_k = std::min(info.num_vectors, fetched);
    if (job.k == 0 || job.k > max_k) {
      throw std::invalid_argument("k must be between 1 and " +
                                  std::to_string(max_k));
    }
    try {
      job.result.set_value(current_->client.PrivateSearch(job.vector, job.k));
    } catch (...) {
      const std::lock_guard lock(mu_);
      drop_current_ = true;
      throw;
    }
  } catch (...) {
    job.result.set_exception(std::current_exception());
  }
}

}  // namespace caracal::client::rpc
