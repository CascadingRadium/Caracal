#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace caracal::common::util {

[[nodiscard]] std::optional<std::string> FlagValue(std::span<char* const> args,
                                                   std::string_view name);
[[nodiscard]] std::string RequiredFlag(std::span<char* const> args,
                                       std::string_view name);

}  // namespace caracal::common::util
