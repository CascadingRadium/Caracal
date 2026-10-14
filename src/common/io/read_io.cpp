#include "src/common/io/read_io.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <utility>

namespace caracal::common::io {

namespace {

[[noreturn]] void Fail(const std::string& what,
                       const std::filesystem::path& path, int err = 0) {
  std::string message = "ReadIO: " + what + ": " + path.string();
  if (err != 0) {
    message += std::string(" (") + std::strerror(err) + ")";
  }
  throw std::runtime_error(message);
}

}  // namespace

ReadIO::ReadIO(const std::filesystem::path& path, ReadMode mode) {
  if (mode == ReadMode::kMap) {
    Map(path);
  } else {
    Copy(path);
  }
}

void ReadIO::Map(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    Fail("cannot open", path, errno);
  }
  fd_ = fd;

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    Release();
    Fail("cannot stat", path, err);
  }
  const auto size = static_cast<std::size_t>(st.st_size);

  if (size > 0) {
    void* addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
      const int err = errno;
      Release();
      Fail("cannot mmap", path, err);
    }
    map_addr_ = addr;
    map_size_ = size;
  }
}

void ReadIO::Copy(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    Fail("cannot open for reading", path);
  }
  const std::streamoff size = in.tellg();
  if (size < 0) {
    Fail("cannot determine size", path);
  }
  in.seekg(0, std::ios::beg);

  copy_.resize(static_cast<std::size_t>(size));
  in.read(reinterpret_cast<char*>(copy_.data()), size);
  if (in.gcount() != size) {
    Fail("short read", path);
  }
}

ReadIO::ReadIO(ReadIO&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      map_addr_(std::exchange(other.map_addr_, nullptr)),
      map_size_(std::exchange(other.map_size_, 0)),
      copy_(std::move(other.copy_)) {
  other.copy_.clear();
}

ReadIO& ReadIO::operator=(ReadIO&& other) noexcept {
  if (this != &other) {
    Release();
    fd_ = std::exchange(other.fd_, -1);
    map_addr_ = std::exchange(other.map_addr_, nullptr);
    map_size_ = std::exchange(other.map_size_, 0);
    copy_ = std::move(other.copy_);
    other.copy_.clear();
  }
  return *this;
}

ReadIO::~ReadIO() { Release(); }

void ReadIO::Release() noexcept {
  if (map_addr_ != nullptr) {
    ::munmap(map_addr_, map_size_);
    map_addr_ = nullptr;
    map_size_ = 0;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

}  // namespace caracal::common::io
