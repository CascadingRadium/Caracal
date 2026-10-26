#include "src/server/index/import.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <utility>
#include <vector>

#include "src/common/io/read_io.hpp"
#include "src/common/io/write_io.hpp"

namespace caracal::server::index {

Corpus Import(const std::filesystem::path& fvecs, std::uint64_t end,
              const std::filesystem::path& scratch) {
  std::ifstream in(fvecs, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Import: cannot open " + fvecs.string());
  }
  std::size_t dims = 0;
  std::vector<std::float32_t> record;
  std::uint64_t at = 0;
  {
    common::io::WriteIO out(scratch);
    while (at < end) {
      std::int32_t d = 0;
      if (end - at < sizeof(d) ||
          !in.read(reinterpret_cast<char*>(&d), sizeof(d))) {
        throw std::invalid_argument("Import: truncated dimension field in " +
                                    fvecs.string());
      }
      if (d <= 0 || (dims != 0 && static_cast<std::size_t>(d) != dims)) {
        throw std::invalid_argument(
            "Import: bad or inconsistent dimension in " + fvecs.string());
      }
      if (dims == 0) {
        dims = static_cast<std::size_t>(d);
        record.resize(dims);
      }
      const std::uint64_t bytes = dims * sizeof(std::float32_t);
      at += sizeof(d);
      if (end - at < bytes || !in.read(reinterpret_cast<char*>(record.data()),
                                       static_cast<std::streamsize>(bytes))) {
        throw std::invalid_argument("Import: truncated record in " +
                                    fvecs.string());
      }
      at += bytes;
      out.Write({reinterpret_cast<const std::uint8_t*>(record.data()), bytes});
    }
    if (dims == 0) {
      throw std::invalid_argument("Import: no vectors in " + fvecs.string());
    }
    out.Close();
  }
  Corpus corpus(common::io::ReadIO(scratch, common::io::ReadMode::kMap), dims);
  std::filesystem::remove(scratch);
  return corpus;
}

}  // namespace caracal::server::index
