#include "src/server/rest/index_admin.hpp"

#include <chrono>
#include <cstddef>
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
#include "src/common/pir/buckets.hpp"

namespace caracal::server::rest {

namespace {

void Fail(brpc::Controller& cntl, int status, int error,
          const std::string& message) {
  cntl.SetFailed(error, "%s", message.c_str());
  cntl.http_response().set_status_code(status);
}

template <typename Fn>
void Serve(google::protobuf::RpcController* controller, const char* what,
           const std::string& index, Fn&& fn) {
  std::string detail;
  auto& cntl = *static_cast<brpc::Controller*>(controller);
  if (cntl.http_request().method() != brpc::HTTP_METHOD_POST) {
    Fail(cntl, brpc::HTTP_STATUS_METHOD_NOT_ALLOWED, brpc::EREQUEST,
         "use POST");
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  std::exception_ptr error;
  bthread::CountdownEvent finished;
  std::thread worker([&] {
    try {
      detail = fn();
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
  } catch (const store::IndexNotFound& e) {
    Fail(cntl, brpc::HTTP_STATUS_NOT_FOUND, brpc::EREQUEST, e.what());
  } catch (const store::IndexConflict& e) {
    Fail(cntl, brpc::HTTP_STATUS_CONFLICT, brpc::EREQUEST, e.what());
  } catch (const std::invalid_argument& e) {
    Fail(cntl, brpc::HTTP_STATUS_BAD_REQUEST, brpc::EREQUEST, e.what());
  } catch (const std::exception& e) {
    Fail(cntl, brpc::HTTP_STATUS_INTERNAL_SERVER_ERROR, brpc::EINTERNAL,
         e.what());
  }
  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - start;
  if (!cntl.Failed()) {
    cntl.response_attachment().clear();
  }
  std::fprintf(stderr, "caracal: %s %s -> %s in %.2f s\n", what, index.c_str(),
               cntl.Failed() ? cntl.ErrorText().c_str() : detail.c_str(),
               took.count());
}

}  // namespace

IndexAdmin::IndexAdmin(store::IndexStore& store) : store_(store) {}

void IndexAdmin::Create(google::protobuf::RpcController* controller,
                        const pb::CreateRequest* request, pb::Empty*,
                        google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  Serve(controller, "create", request->index(), [&] {
    const common::pir::LayoutKind layout =
        request->layout().empty() ? common::pir::LayoutKind::kColoring
                                  : common::pir::ParseLayout(request->layout());
    store_.Create(request->index(), layout);
    return "created with the " + std::string(common::pir::LayoutName(layout)) +
           " layout";
  });
}

void IndexAdmin::Ingest(google::protobuf::RpcController* controller,
                        const pb::IngestRequest* request, pb::Empty*,
                        google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  Serve(controller, "ingest", request->index(), [&] {
    if (request->index().empty()) {
      throw std::invalid_argument("index is required");
    }
    const std::string& op = request->operator_();
    const std::vector<std::float32_t> vectors(request->vectors().begin(),
                                              request->vectors().end());
    const std::vector<std::uint64_t> ids(request->ids().begin(),
                                         request->ids().end());
    if (op.empty()) {
      if (!ids.empty()) {
        throw std::invalid_argument("ingest takes no ids");
      }
      const std::size_t total =
          store_.Ingest(request->index(), vectors, request->dims());
      return std::to_string(total) + " vectors";
    }
    if (op == "update") {
      const std::size_t count =
          store_.Update(request->index(), ids, vectors, request->dims());
      return std::to_string(count) + " updates";
    }
    if (op == "delete") {
      if (!vectors.empty()) {
        throw std::invalid_argument("delete takes no vectors");
      }
      const std::size_t count = store_.Remove(request->index(), ids);
      return std::to_string(count) + " deletes";
    }
    throw std::invalid_argument("operator must be absent, update or delete");
  });
}

void IndexAdmin::Rebuild(google::protobuf::RpcController* controller,
                         const pb::IndexRequest* request, pb::Empty*,
                         google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  Serve(controller, "rebuild", request->index(), [&] {
    const store::RebuildResult result = store_.Rebuild(request->index());
    return std::to_string(result.num_vectors) + " vectors in " +
           std::to_string(result.num_lists) + " lists, " +
           (result.layout == common::pir::LayoutKind::kCuckoo
                ? std::string("cuckoo layout")
                : std::to_string(result.num_buckets) +
                      " buckets, coloring layout");
  });
}

void IndexAdmin::Delete(google::protobuf::RpcController* controller,
                        const pb::IndexRequest* request, pb::Empty*,
                        google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  Serve(controller, "delete", request->index(), [&] {
    store_.Delete(request->index());
    return std::string("deleted");
  });
}

}  // namespace caracal::server::rest
