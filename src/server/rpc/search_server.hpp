#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "bthread/condition_variable.h"
#include "bthread/mutex.h"
#include "google/protobuf/service.h"
#include "src/common/rpc/caracal.pb.h"
#include "src/server/query/service.hpp"
#include "src/server/store/index_store.hpp"

namespace caracal::server::rpc {

class Session;

class SearchServer final : public common::rpc::pb::Caracal {
 public:
  SearchServer(store::IndexStore& store,
               caracal::server::query::QueryServiceOptions options,
               std::chrono::milliseconds slot_wait);
  ~SearchServer() override;

  void Connect(google::protobuf::RpcController* controller,
               const common::rpc::pb::ConnectRequest* request,
               common::rpc::pb::ConnectResponse* response,
               google::protobuf::Closure* done) override;

 private:
  struct Running {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  bool AcquireSlot(const std::string& replaces, const std::string& token);
  void ReleaseSlot(const std::string& token);
  void Serve(std::unique_ptr<Session> session, std::uint64_t watch,
             std::string token, std::string peer,
             std::shared_ptr<std::atomic<bool>> done);
  store::IndexStore& store_;
  caracal::server::query::QueryServiceOptions options_;
  std::chrono::milliseconds slot_wait_;
  bthread::Mutex slot_mu_;
  bthread::ConditionVariable slot_cv_;
  std::set<std::string> live_;
  std::mutex threads_mu_;
  std::vector<Running> threads_;
};

}  // namespace caracal::server::rpc
