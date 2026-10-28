#include "src/common/mpc/session.hpp"

#include <stdexcept>
#include <utility>

#include "libspu/core/context.h"
#include "libspu/mpc/factory.h"
#include "yacl/link/context.h"

namespace caracal::common::mpc {

struct Session::Impl {
  std::shared_ptr<yacl::link::Context> link;
  std::unique_ptr<spu::SPUContext> sctx;
  std::unique_ptr<spu::KernelEvalContext> kctx;
};

Session::Session(std::shared_ptr<yacl::link::Context> link)
    : impl_(std::make_unique<Impl>()) {
  if (link == nullptr || link->WorldSize() != 2) {
    throw std::invalid_argument("Session: needs a two-party link");
  }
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

}  // namespace caracal::common::mpc
