#pragma once

#include <array>
#include <memory>
#include <string>

#include "yacl/link/context.h"

namespace caracal::testing {

[[nodiscard]] std::array<std::shared_ptr<yacl::link::Context>, 2>
InMemoryLinkPair(const std::string& id = "caracal");

}  // namespace caracal::testing
