// SPDX-License-Identifier: Apache-2.0
#include "src/data/fvecs.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <vector>

namespace caracal::data {

VectorTable ReadFvecs(const std::filesystem::path& path, std::size_t max_rows,
                      float scale) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("ReadFvecs: cannot open " + path.string());
  }

  std::size_t dims = 0;
  std::vector<std::float32_t> values;
  std::vector<float> record;
  for (std::size_t row = 0; row < max_rows; ++row) {
    std::int32_t d = 0;
    if (!in.read(reinterpret_cast<char*>(&d), sizeof(d))) {
      if (in.gcount() == 0 && in.eof()) {
        break;  // clean end of file
      }
      throw std::invalid_argument("ReadFvecs: truncated dimension field");
    }
    if (d <= 0 || (dims != 0 && static_cast<std::size_t>(d) != dims)) {
      throw std::invalid_argument("ReadFvecs: bad or inconsistent dimension");
    }
    if (dims == 0) {
      dims = static_cast<std::size_t>(d);
      record.resize(dims);
    }
    if (!in.read(reinterpret_cast<char*>(record.data()),
                 static_cast<std::streamsize>(dims * sizeof(float)))) {
      throw std::invalid_argument("ReadFvecs: truncated record");
    }
    for (const float v : record) {
      values.push_back(static_cast<std::float32_t>(v * scale));
    }
  }
  if (values.empty()) {
    throw std::invalid_argument("ReadFvecs: no vectors in " + path.string());
  }
  return VectorTable(dims, std::move(values));
}

}  // namespace caracal::data
