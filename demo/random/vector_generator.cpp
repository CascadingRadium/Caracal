#include "demo/random/vector_generator.hpp"

#include <utility>

#include "src/utils/random.hpp"

namespace caracal::demo {

VectorGenerator::VectorGenerator(std::size_t dims, std::size_t num_vecs,
                                 std::uint64_t seed)
    : dims_(dims),
      num_vecs_(num_vecs),
      table_(utils::UniformTable(dims, num_vecs, seed)) {}

std::vector<std::float32_t> VectorGenerator::release() && {
  num_vecs_ = 0;
  return std::move(table_);
}

}  // namespace caracal::demo
