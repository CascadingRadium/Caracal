#include "src/common/io/write_io.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace caracal::common::io {

namespace {

[[noreturn]] void Fail(const std::string& what,
                       const std::filesystem::path& path, int err = 0) {
  std::string message = "WriteIO: " + what + ": " + path.string();
  if (err != 0) {
    message += std::string(" (") + std::strerror(err) + ")";
  }
  throw std::runtime_error(message);
}

}  // namespace

WriteIO::WriteIO(const std::filesystem::path& path) : path_(path) {
  fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd_ < 0) {
    Fail("cannot open for writing", path_, errno);
  }
}

WriteIO::~WriteIO() { Discard(); }

void WriteIO::Discard() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
}

void WriteIO::Write(std::span<const std::uint8_t> bytes) {
  if (fd_ < 0) {
    Fail("write after close", path_);
  }
  const std::uint8_t* data = bytes.data();
  std::size_t left = bytes.size();
  while (left > 0) {
    const ssize_t done = ::write(fd_, data, left);
    if (done < 0) {
      if (errno == EINTR) {
        continue;
      }
      Fail("write failed", path_, errno);
    }
    data += done;
    left -= static_cast<std::size_t>(done);
  }
}

void WriteIO::CopyFrom(int source_fd, std::size_t source_offset,
                       std::size_t length) {
  if (fd_ < 0) {
    Fail("copy after close", path_);
  }
  auto offset = static_cast<off64_t>(source_offset);
  while (length > 0) {
    const ssize_t done =
        ::copy_file_range(source_fd, &offset, fd_, nullptr, length, 0);
    if (done < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (errno == ENOSYS || errno == EXDEV || errno == EINVAL ||
          errno == EOPNOTSUPP) {
        Fail("copy_file_range not supported by kernel or filesystem", path_);
      }
      Fail("copy failed", path_, errno);
    }
    if (done == 0) {
      Fail("source is shorter than the requested range", path_);
    }
    length -= static_cast<std::size_t>(done);
  }
}

void WriteIO::Close() {
  if (fd_ < 0) {
    Fail("close twice", path_);
  }
  const int fd = std::exchange(fd_, -1);
  if (::close(fd) != 0) {
    const int err = errno;
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
    Fail("close failed", path_, err);
  }
}

}  // namespace caracal::common::io
