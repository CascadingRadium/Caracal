#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace yacl::link {
class Context;
}
namespace spu {
class KernelEvalContext;
}

namespace caracal::common::mpc {

inline constexpr std::size_t kClientRank = 0;
inline constexpr std::size_t kServerRank = 1;

[[nodiscard]] std::array<std::shared_ptr<yacl::link::Context>, 2>
MakeInMemoryLinkPair(const std::string& id = "caracal");

[[nodiscard]] std::array<std::shared_ptr<yacl::link::Context>, 2>
MakeLoopbackBrpcLinkPair(std::uint16_t base_port,
                         const std::string& id = "caracal");

class Session {
 public:
  explicit Session(std::shared_ptr<yacl::link::Context> link);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] std::size_t rank() const;
  [[nodiscard]] std::size_t peer() const { return 1 - rank(); }
  [[nodiscard]] yacl::link::Context& link() const;
  [[nodiscard]] spu::KernelEvalContext* kernel() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace caracal::common::mpc
