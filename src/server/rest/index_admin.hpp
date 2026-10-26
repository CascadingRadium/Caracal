#pragma once

#include "google/protobuf/service.h"
#include "src/server/rest/admin.pb.h"
#include "src/server/store/index_store.hpp"

namespace caracal::server::rest {

class IndexAdmin final : public pb::Admin {
 public:
  explicit IndexAdmin(store::IndexStore& store);

  void Create(google::protobuf::RpcController* controller,
              const pb::IndexRequest* request, pb::Empty* response,
              google::protobuf::Closure* done) override;
  void Ingest(google::protobuf::RpcController* controller,
              const pb::IngestRequest* request, pb::IngestResponse* response,
              google::protobuf::Closure* done) override;
  void Rebuild(google::protobuf::RpcController* controller,
               const pb::IndexRequest* request, pb::RebuildResponse* response,
               google::protobuf::Closure* done) override;
  void Delete(google::protobuf::RpcController* controller,
              const pb::IndexRequest* request, pb::Empty* response,
              google::protobuf::Closure* done) override;

 private:
  store::IndexStore& store_;
};

}  // namespace caracal::server::rest
