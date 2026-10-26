#pragma once

#include "google/protobuf/service.h"
#include "src/client/grpc/private_searcher.hpp"
#include "src/client/rest/http.pb.h"

namespace caracal::client::rest {

class HttpService final : public pb::Http {
 public:
  explicit HttpService(const grpc::PrivateSearcher& searcher);

  void Search(google::protobuf::RpcController* controller,
              const pb::SearchRequest* request, pb::SearchResponse* response,
              google::protobuf::Closure* done) override;

 private:
  const grpc::PrivateSearcher& searcher_;
};

}  // namespace caracal::client::rest
