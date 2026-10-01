// SPDX-License-Identifier: Apache-2.0
#include "src/io/io.hpp"

#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <system_error>

namespace caracal::io {

namespace {

[[noreturn]] void Fail(const std::string& what,
                       const std::filesystem::path& path) {
  throw std::runtime_error("IO: " + what + ": " + path.string());
}

}  // namespace

void IO::Write(const std::filesystem::path& path,
               std::span<const std::uint8_t> bytes) {
  std::filesystem::path tmp = path;
  tmp += ".tmp";

  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      Fail("cannot open for writing", tmp);
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) {
      out.close();
      std::error_code ignored;
      std::filesystem::remove(tmp, ignored);
      Fail("write failed", tmp);
    }
  }

  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    Fail("cannot move into place (" + ec.message() + ")", path);
  }
}

std::vector<std::uint8_t> IO::Read(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    Fail("cannot open for reading", path);
  }
  const std::streamoff size = in.tellg();
  if (size < 0) {
    Fail("cannot determine size", path);
  }
  in.seekg(0, std::ios::beg);

  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  in.read(reinterpret_cast<char*>(bytes.data()), size);
  if (in.gcount() != size) {
    Fail("short read", path);
  }
  return bytes;
}

}  // namespace caracal::io
