#pragma once

#include "google/protobuf/service.h"
#include "src/client/rest/http.pb.h"
#include "src/client/rpc/search_client.hpp"

namespace caracal::client::rest {

class CaracalClient final : public pb::Http {
 public:
  explicit CaracalClient(const rpc::SearchClient& search_client);

  void Search(google::protobuf::RpcController* controller,
              const pb::SearchRequest* request, pb::SearchResponse* response,
              google::protobuf::Closure* done) override;

 private:
  const rpc::SearchClient& search_client_;
};

}  // namespace caracal::client::rest
