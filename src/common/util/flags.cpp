#include "src/common/util/flags.hpp"

#include <stdexcept>
#include <utility>

namespace caracal::common::util {

std::optional<std::string> FlagValue(std::span<char* const> args,
                                     std::string_view name) {
  const std::string prefix = "--" + std::string(name) + "=";
  for (const char* arg : args) {
    const std::string_view view(arg);
    if (view.starts_with(prefix)) {
      return std::string(view.substr(prefix.size()));
    }
  }
  return std::nullopt;
}

std::string RequiredFlag(std::span<char* const> args, std::string_view name) {
  std::optional<std::string> value = FlagValue(args, name);
  if (!value.has_value() || value->empty()) {
    throw std::invalid_argument("missing --" + std::string(name) + "=...");
  }
  return *std::move(value);
}

}  // namespace caracal::common::util
