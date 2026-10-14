#include "src/server/index/cluster.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "src/testing/check.hpp"

namespace {

using caracal::server::index::Cluster;

void TestHoldsCentroidAndMembers() {
  const Cluster cluster({1.0F32, 2.0F32, 3.0F32}, {4, 7, 9});
  EXPECT(cluster.dims() == 3);
  EXPECT(cluster.centroid()[1] == 2.0F32);
  EXPECT(cluster.size() == 3);
  EXPECT(cluster.members()[0] == 4);
  EXPECT(cluster.members()[2] == 9);
}

void TestEmptyMembersAllowed() {
  const Cluster cluster({0.0F32}, {});
  EXPECT(cluster.size() == 0);
}

void TestRejectsEmptyCentroid() {
  bool threw = false;
  try {
    Cluster bad({}, {1, 2});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT(threw);
}

}  // namespace

int main() {
  TestHoldsCentroidAndMembers();
  TestEmptyMembersAllowed();
  TestRejectsEmptyCentroid();
  std::puts("cluster_test: all checks passed");
  return 0;
}
