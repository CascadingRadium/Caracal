#pragma once

#include <cstddef>
#include <memory>

namespace yacl::link {
class Context;
}
namespace spu {
class KernelEvalContext;
}

namespace caracal::common::mpc {

inline constexpr std::size_t kClientRank = 0;
inline constexpr std::size_t kServerRank = 1;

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
