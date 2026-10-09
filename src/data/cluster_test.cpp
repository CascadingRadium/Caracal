// SPDX-License-Identifier: Apache-2.0
#include "src/data/cluster.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "src/data/distance.hpp"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::data::Cluster;
using caracal::data::L2Squared;

void TestHoldsCentroidAndMembers() {
  const Cluster cluster({1.0F32, 2.0F32, 3.0F32}, {4, 7, 9});
  CHECK(cluster.dims() == 3);
  CHECK(cluster.centroid()[1] == 2.0F32);
  CHECK(cluster.size() == 3);
  CHECK(!cluster.empty());
  CHECK(cluster.members()[0] == 4);
  CHECK(cluster.members()[2] == 9);
}

void TestEmptyMembersAllowed() {
  const Cluster cluster({0.0F32}, {});
  CHECK(cluster.empty());
  CHECK(cluster.size() == 0);
}

void TestRejectsEmptyCentroid() {
  bool threw = false;
  try {
    Cluster bad({}, {1, 2});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

void TestL2Squared() {
  const std::vector<std::float32_t> a = {0.0F32, 0.0F32};
  const std::vector<std::float32_t> b = {3.0F32, 4.0F32};
  CHECK(L2Squared(a, b) == 25.0F32);
  CHECK(L2Squared(b, b) == 0.0F32);

  bool threw = false;
  try {
    const std::vector<std::float32_t> c = {1.0F32};
    (void)L2Squared(a, c);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  TestHoldsCentroidAndMembers();
  TestEmptyMembersAllowed();
  TestRejectsEmptyCentroid();
  TestL2Squared();
  std::puts("cluster_test: all checks passed");
  return 0;
}
