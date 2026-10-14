#include "src/server/query/query.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"
#include "src/testing/check.hpp"

namespace {

using caracal::server::query::IndexShape;

template <typename Fn>
bool Rejects(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

const IndexShape kShape{.dims = 4, .num_vectors = 100, .num_lists = 10};

void TestValidateQuery() {
  const std::vector<std::float32_t> q(4, 1.0F32);
  const auto ok = caracal::server::query::ValidateQuery(kShape, q, 10, 5);
  EXPECT(ok.vector().size() == 4 && ok.nprobe() == 10 && ok.k() == 5);

  const std::vector<std::float32_t> wrong(3, 1.0F32);
  EXPECT(Rejects([&] {
    (void)caracal::server::query::ValidateQuery(kShape, wrong, 1, 1);
  }));
  EXPECT(Rejects(
      [&] { (void)caracal::server::query::ValidateQuery(kShape, q, 0, 1); }));
  EXPECT(Rejects(
      [&] { (void)caracal::server::query::ValidateQuery(kShape, q, 11, 1); }));
  EXPECT(Rejects(
      [&] { (void)caracal::server::query::ValidateQuery(kShape, q, 1, 0); }));
}

void TestValidateEncryptedQuery() {
  const std::vector<seal::Ciphertext> four(4);
  const auto ok =
      caracal::server::query::ValidateEncryptedQuery(kShape, four, 24);
  EXPECT(ok.ciphertexts().size() == 4);

  const std::vector<seal::Ciphertext> three(3);
  EXPECT(Rejects([&] {
    (void)caracal::server::query::ValidateEncryptedQuery(kShape, three, 24);
  }));
  EXPECT(Rejects([&] {
    (void)caracal::server::query::ValidateEncryptedQuery(kShape, four, 16);
  }));
  EXPECT(Rejects([&] {
    (void)caracal::server::query::ValidateEncryptedQuery(kShape, four, 0);
  }));
}

void TestValidateSelection() {
  const auto ok = caracal::server::query::ValidateSelection(8, 4, 8);
  EXPECT(ok.nprobe() == 4 && ok.num_bins() == 8);
  EXPECT(Rejects(
      [] { (void)caracal::server::query::ValidateSelection(8, 0, 8); }));
  EXPECT(Rejects(
      [] { (void)caracal::server::query::ValidateSelection(8, 8, 4); }));
  EXPECT(Rejects(
      [] { (void)caracal::server::query::ValidateSelection(8, 4, 9); }));
}

}  // namespace

int main() {
  TestValidateQuery();
  TestValidateEncryptedQuery();
  TestValidateSelection();
  std::puts("query_test: all passed");
  return 0;
}
