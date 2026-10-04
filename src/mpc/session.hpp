// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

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

namespace caracal::mpc {

// Party ranks used throughout Caracal's two-party protocols.
inline constexpr std::size_t kClientRank = 0;
inline constexpr std::size_t kServerRank = 1;

// Two connected in-memory YACL links (index = rank), standing in for a
// network connection between client and server. Each thread gets one.
[[nodiscard]] std::array<std::shared_ptr<yacl::link::Context>, 2>
MakeInMemoryLinkPair(const std::string& id = "caracal");

// The same pair over YACL's brpc (TCP) transport on 127.0.0.1, ports
// base_port (rank 0) and base_port + 1 (rank 1), with default link options as
// in OpenPanther's MakeLink. For measuring under a shaped loopback (tc
// netem); both ends live in this process.
[[nodiscard]] std::array<std::shared_ptr<yacl::link::Context>, 2>
MakeLoopbackBrpcLinkPair(std::uint16_t base_port,
                         const std::string& id = "caracal");

// One party's secure-computation context: a SecretFlow SPU context running
// the Cheetah two-party protocol (ring Z_2^32) over `link`. The OT-based
// primitives (secure comparison, oblivious selection) run through it.
//
// Both parties must hold a Session over the two ends of the same link pair
// and call the same protocol functions in the same order.
//
// Construction is itself a joint step: setting up the SPU context exchanges
// messages with the peer, so both parties must construct their Sessions at
// about the same time (otherwise the first one blocks until the link's
// receive timeout). Create it when entering the first joint protocol step.
// Not copyable.
class Session {
 public:
  // Throws std::invalid_argument if `link` is null or not a two-party link.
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

}  // namespace caracal::mpc
