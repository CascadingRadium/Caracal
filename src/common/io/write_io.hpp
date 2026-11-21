#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace caracal::common::io {

class WriteIO {
 public:
  explicit WriteIO(const std::filesystem::path& path);
  WriteIO(const WriteIO&) = delete;
  WriteIO& operator=(const WriteIO&) = delete;
  ~WriteIO();

  void Write(std::span<const std::uint8_t> bytes);
  void Close();

 private:
  void Discard() noexcept;
  std::filesystem::path path_;
  int fd_ = -1;
};

}  // namespace caracal::common::io
