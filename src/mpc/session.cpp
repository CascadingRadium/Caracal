// SPDX-License-Identifier: Apache-2.0
#include "src/mpc/session.hpp"

#include <future>
#include <stdexcept>
#include <utility>

#include "libspu/core/context.h"
#include "libspu/mpc/factory.h"
#include "yacl/link/context.h"
#include "yacl/link/factory.h"

namespace caracal::mpc {

std::array<std::shared_ptr<yacl::link::Context>, 2> MakeInMemoryLinkPair(
    const std::string& id) {
  yacl::link::ContextDesc desc;
  desc.id = id;
  for (std::size_t rank = 0; rank < 2; ++rank) {
    desc.parties.push_back(
        {"caracal_party_" + std::to_string(rank), "in-memory"});
  }
  std::array<std::shared_ptr<yacl::link::Context>, 2> links;
  for (std::size_t rank = 0; rank < 2; ++rank) {
    links[rank] = yacl::link::FactoryMem().CreateContext(desc, rank);
  }
  // Both ends must connect at the same time.
  auto peer = std::async(std::launch::async, [&] { links[1]->ConnectToMesh(); });
  links[0]->ConnectToMesh();
  peer.get();
  return links;
}

struct Session::Impl {
  std::shared_ptr<yacl::link::Context> link;
  std::unique_ptr<spu::SPUContext> sctx;
  std::unique_ptr<spu::KernelEvalContext> kctx;
};

Session::Session(std::shared_ptr<yacl::link::Context> link)
    : impl_(std::make_unique<Impl>()) {
  if (link == nullptr || link->WorldSize() != 2) {
    throw std::invalid_argument("mpc::Session: needs a two-party link");
  }
  // Same setup as OpenPanther's MakeSPUContext: Cheetah over Z_2^32.
  spu::RuntimeConfig config;
  config.protocol = spu::ProtocolKind::CHEETAH;
  config.field = spu::FieldType::FM32;

  impl_->link = std::move(link);
  impl_->sctx = std::make_unique<spu::SPUContext>(config, impl_->link);
  spu::mpc::Factory::RegisterProtocol(impl_->sctx.get(), impl_->link);
  impl_->kctx = std::make_unique<spu::KernelEvalContext>(impl_->sctx.get());
}

Session::~Session() = default;

std::size_t Session::rank() const { return impl_->link->Rank(); }

yacl::link::Context& Session::link() const { return *impl_->link; }

spu::KernelEvalContext* Session::kernel() const { return impl_->kctx.get(); }

}  // namespace caracal::mpc
