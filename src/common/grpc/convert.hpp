#pragma once

#include "src/common/grpc/caracal.pb.h"
#include "src/common/protocol/messages.hpp"

namespace caracal::common::grpc {

void ToProto(const common::protocol::Request& request, pb::Request& out);
void ToProto(const common::protocol::Response& response, pb::Response& out);
[[nodiscard]] common::protocol::Request FromProto(const pb::Request& request);
[[nodiscard]] common::protocol::Response FromProto(
    const pb::Response& response);

}  // namespace caracal::common::grpc
