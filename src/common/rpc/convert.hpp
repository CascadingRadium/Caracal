#pragma once

#include "src/common/protocol/messages.hpp"
#include "src/common/rpc/caracal.pb.h"

namespace caracal::common::rpc {

void ToProto(const common::protocol::Request& request, pb::Request& out);
void ToProto(const common::protocol::Response& response, pb::Response& out);
[[nodiscard]] common::protocol::Request FromProto(const pb::Request& request);
[[nodiscard]] common::protocol::Response FromProto(
    const pb::Response& response);

}  // namespace caracal::common::rpc
