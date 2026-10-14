#include "src/server/query/query.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <stdfloat>
#include <vector>

#include "seal/seal.h"

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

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
  CHECK(ok.vector().size() == 4 && ok.nprobe() == 10 && ok.k() == 5);

  const std::vector<std::float32_t> wrong(3, 1.0F32);
  CHECK(Rejects([&] {
    (void)caracal::server::query::ValidateQuery(kShape, wrong, 1, 1);
  }));
  CHECK(Rejects(
      [&] { (void)caracal::server::query::ValidateQuery(kShape, q, 0, 1); }));
  CHECK(Rejects(
      [&] { (void)caracal::server::query::ValidateQuery(kShape, q, 11, 1); }));
  CHECK(Rejects(
      [&] { (void)caracal::server::query::ValidateQuery(kShape, q, 1, 0); }));
}

void TestValidateEncryptedQuery() {
  const std::vector<seal::Ciphertext> four(4);
  const auto ok =
      caracal::server::query::ValidateEncryptedQuery(kShape, four, 24);
  CHECK(ok.ciphertexts().size() == 4);

  const std::vector<seal::Ciphertext> three(3);
  CHECK(Rejects([&] {
    (void)caracal::server::query::ValidateEncryptedQuery(kShape, three, 24);
  }));
  // 4 * 255^2 = 260100 does not fit under 2^(bits-1) - 1 for bits = 16.
  CHECK(Rejects([&] {
    (void)caracal::server::query::ValidateEncryptedQuery(kShape, four, 16);
  }));
  CHECK(Rejects([&] {
    (void)caracal::server::query::ValidateEncryptedQuery(kShape, four, 0);
  }));
}

void TestValidateSelection() {
  const auto ok = caracal::server::query::ValidateSelection(8, 4, 8);
  CHECK(ok.nprobe() == 4 && ok.num_bins() == 8);
  CHECK(Rejects(
      [] { (void)caracal::server::query::ValidateSelection(8, 0, 8); }));
  CHECK(Rejects(
      [] { (void)caracal::server::query::ValidateSelection(8, 8, 4); }));
  CHECK(Rejects(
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
