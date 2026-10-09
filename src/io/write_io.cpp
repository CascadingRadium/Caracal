// SPDX-License-Identifier: Apache-2.0
#include "src/io/write_io.hpp"

#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <system_error>

namespace caracal::io
{

  namespace
  {

    [[noreturn]] void Fail(const std::string &what,
                           const std::filesystem::path &path)
    {
      throw std::runtime_error("WriteIO: " + what + ": " + path.string());
    }

  } // namespace

  void WriteIO::Write(const std::filesystem::path &path,
                      std::span<const std::uint8_t> bytes)
  {
    std::filesystem::path tmp = path;
    tmp += ".tmp";

    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out)
      {
        Fail("cannot open for writing", tmp);
      }
      out.write(reinterpret_cast<const char *>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out)
      {
        out.close();
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        Fail("write failed", tmp);
      }
    }

    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec)
    {
      std::error_code ignored;
      std::filesystem::remove(tmp, ignored);
      Fail("cannot move into place (" + ec.message() + ")", path);
    }
  }

} // namespace caracal::io
