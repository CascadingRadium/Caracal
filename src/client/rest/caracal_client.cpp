#include "src/client/rest/caracal_client.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <thread>
#include <vector>

#include "brpc/closure_guard.h"
#include "brpc/controller.h"
#include "brpc/http_status_code.h"
#include "bthread/countdown_event.h"

namespace caracal::client::rest {

namespace {

void Fail(brpc::Controller& cntl, int status, int error,
          const std::string& message) {
  cntl.SetFailed(error, "%s", message.c_str());
  cntl.http_response().set_status_code(status);
}

}  // namespace

CaracalClient::CaracalClient(const rpc::SearchClient& search_client)
    : search_client_(search_client) {}

void CaracalClient::Search(google::protobuf::RpcController* controller,
                           const pb::SearchRequest* request,
                           pb::SearchResponse* response,
                           google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  auto& cntl = *static_cast<brpc::Controller*>(controller);
  if (cntl.http_request().method() != brpc::HTTP_METHOD_POST) {
    Fail(cntl, brpc::HTTP_STATUS_METHOD_NOT_ALLOWED, brpc::EREQUEST,
         "use POST");
    return;
  }
  const std::vector<std::float32_t> vector(request->vector().begin(),
                                           request->vector().end());
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> ids;
  std::exception_ptr error;
  bthread::CountdownEvent finished;
  std::thread worker([&] {
    try {
      ids = search_client_.Search(vector, request->k());
    } catch (...) {
      error = std::current_exception();
    }
    finished.signal();
  });
  finished.wait();
  worker.join();
  try {
    if (error) {
      std::rethrow_exception(error);
    }
    response->mutable_ids()->Add(ids.begin(), ids.end());
  } catch (const std::invalid_argument& e) {
    Fail(cntl, brpc::HTTP_STATUS_BAD_REQUEST, brpc::EREQUEST, e.what());
  } catch (const caracal::client::ServerError& e) {
    Fail(cntl, brpc::HTTP_STATUS_BAD_REQUEST, brpc::EREQUEST, e.what());
  } catch (const std::exception& e) {
    Fail(cntl, brpc::HTTP_STATUS_BAD_GATEWAY, brpc::EINTERNAL, e.what());
  }
  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - start;
  std::fprintf(stderr, "caracal: search k=%u -> %s in %.2f s\n", request->k(),
               cntl.Failed()
                   ? cntl.ErrorText().c_str()
                   : (std::to_string(response->ids_size()) + " ids").c_str(),
               took.count());
}

}  // namespace caracal::client::rest
