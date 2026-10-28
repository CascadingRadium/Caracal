#include "src/testing/links.hpp"

#include <cstddef>
#include <future>

#include "yacl/link/factory.h"

namespace caracal::testing {

std::array<std::shared_ptr<yacl::link::Context>, 2> InMemoryLinkPair(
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
  auto peer =
      std::async(std::launch::async, [&] { links[1]->ConnectToMesh(); });
  links[0]->ConnectToMesh();
  peer.get();
  return links;
}

}  // namespace caracal::testing
