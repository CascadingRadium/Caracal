#pragma once

#include "google/protobuf/service.h"
#include "src/client/grpc/private_searcher.hpp"
#include "src/common/grpc/http.pb.h"

namespace caracal::client::grpc {

class HttpService final : public common::grpc::pb::Http {
 public:
  explicit HttpService(PrivateSearcher& searcher);

  void Search(google::protobuf::RpcController* controller,
              const common::grpc::pb::SearchRequest* request,
              common::grpc::pb::SearchResponse* response,
              google::protobuf::Closure* done) override;

 private:
  PrivateSearcher& searcher_;
};

}  // namespace caracal::client::grpc
