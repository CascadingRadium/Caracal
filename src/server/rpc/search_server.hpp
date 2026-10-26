#pragma once

#include <chrono>
#include <memory>
#include <string>
#include <thread>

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
  SearchServer(const store::IndexStore& store,
               caracal::server::query::QueryServiceOptions options,
               std::chrono::milliseconds slot_wait);
  ~SearchServer() override;

  void Connect(google::protobuf::RpcController* controller,
               const common::rpc::pb::ConnectRequest* request,
               common::rpc::pb::ConnectResponse* response,
               google::protobuf::Closure* done) override;

 private:
  bool AcquireSlot();
  void ReleaseSlot();
  void Serve(std::unique_ptr<Session> session, std::string peer);
  const store::IndexStore& store_;
  caracal::server::query::QueryServiceOptions options_;
  std::chrono::milliseconds slot_wait_;
  bthread::Mutex slot_mu_;
  bthread::ConditionVariable slot_cv_;
  bool busy_ = false;
  std::thread session_thread_;
};

}  // namespace caracal::server::rpc
