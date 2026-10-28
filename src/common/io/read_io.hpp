#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace caracal::common::io {

class ReadIO {
 public:
  explicit ReadIO(const std::filesystem::path& path);
  ReadIO(const ReadIO&) = delete;
  ReadIO& operator=(const ReadIO&) = delete;
  ReadIO(ReadIO&& other) noexcept;
  ReadIO& operator=(ReadIO&& other) noexcept;
  ~ReadIO();

  [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
    return {static_cast<const std::uint8_t*>(map_addr_), map_size_};
  }
  [[nodiscard]] std::size_t size() const noexcept { return bytes().size(); }
  [[nodiscard]] int fd() const noexcept { return fd_; }

 private:
  void Release() noexcept;
  int fd_ = -1;
  void* map_addr_ = nullptr;
  std::size_t map_size_ = 0;
};

}  // namespace caracal::common::io
