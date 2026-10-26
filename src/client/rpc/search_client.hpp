#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <thread>
#include <vector>

namespace caracal::client::rpc {

class QueueTimeout : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class SearchClient {
 public:
  SearchClient(std::string server_address,
               std::chrono::milliseconds queue_timeout);
  SearchClient(const SearchClient&) = delete;
  SearchClient& operator=(const SearchClient&) = delete;
  ~SearchClient();

  [[nodiscard]] std::vector<std::uint32_t> Search(
      const std::string& index, std::span<const std::float32_t> vector,
      std::size_t k);

 private:
  struct Job;
  struct Warm;
  [[nodiscard]] std::unique_ptr<Warm> Open(const std::string& index,
                                           const std::string& replaces);
  void OnIndexChanged(std::uint64_t id);
  void Work();
  void Run(Job& job);
  void Replace(std::string index, std::string replaces);
  std::string address_;
  std::chrono::milliseconds queue_timeout_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> queue_;
  bool stopping_ = false;
  std::uint64_t next_id_ = 0;
  std::uint64_t current_id_ = 0;
  std::uint64_t warming_id_ = 0;
  bool changed_ = false;
  bool warming_ = false;
  bool drop_current_ = false;
  std::unique_ptr<Warm> current_;
  std::unique_ptr<Warm> ready_;
  std::thread warmer_;
  std::thread worker_;
};

}  // namespace caracal::client::rpc
