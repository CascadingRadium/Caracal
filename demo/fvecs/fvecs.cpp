#include "demo/fvecs/fvecs.hpp"

#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <vector>

#include "src/common/io/write_io.hpp"

namespace caracal::demo {

std::size_t ImportFvecs(const std::filesystem::path& fvecs,
                        const std::filesystem::path& out, std::size_t max_rows,
                        float scale) {
  std::ifstream in(fvecs, std::ios::binary);
  if (!in) {
    throw std::runtime_error("ImportFvecs: cannot open " + fvecs.string());
  }
  common::io::WriteIO corpus(out);

  std::size_t dims = 0;
  std::size_t rows = 0;
  std::vector<float> record;
  for (; rows < max_rows; ++rows) {
    std::int32_t d = 0;
    if (!in.read(reinterpret_cast<char*>(&d), sizeof(d))) {
      if (in.gcount() == 0 && in.eof()) {
        break;
      }
      throw std::invalid_argument("ImportFvecs: truncated dimension field");
    }
    if (d <= 0 || (dims != 0 && static_cast<std::size_t>(d) != dims)) {
      throw std::invalid_argument("ImportFvecs: bad or inconsistent dimension");
    }
    if (dims == 0) {
      dims = static_cast<std::size_t>(d);
      record.resize(dims);
    }
    if (!in.read(reinterpret_cast<char*>(record.data()),
                 static_cast<std::streamsize>(dims * sizeof(float)))) {
      throw std::invalid_argument("ImportFvecs: truncated record");
    }
    for (float& v : record) {
      v *= scale;
    }
    corpus.Write({reinterpret_cast<const std::uint8_t*>(record.data()),
                  record.size() * sizeof(float)});
  }
  if (rows == 0) {
    throw std::invalid_argument(": no vectors in " + fvecs.string());
  }
  corpus.Close();
  return dims;
}

}  // namespace caracal::demo
