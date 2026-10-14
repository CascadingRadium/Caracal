#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace caracal::common::io {

enum class ReadMode {
  kCopy,
  kMap,
};

class ReadIO {
 public:
  explicit ReadIO(const std::filesystem::path& path,
                  ReadMode mode = ReadMode::kCopy);
  ReadIO(const ReadIO&) = delete;
  ReadIO& operator=(const ReadIO&) = delete;
  ReadIO(ReadIO&& other) noexcept;
  ReadIO& operator=(ReadIO&& other) noexcept;
  ~ReadIO();

  [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
    if (map_addr_ != nullptr) {
      return {static_cast<const std::uint8_t*>(map_addr_), map_size_};
    }
    return copy_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return bytes().size(); }
  [[nodiscard]] bool mapped() const noexcept { return map_addr_ != nullptr; }
  [[nodiscard]] int fd() const noexcept { return fd_; }

 private:
  void Map(const std::filesystem::path& path);
  void Copy(const std::filesystem::path& path);
  void Release() noexcept;

  int fd_ = -1;
  void* map_addr_ = nullptr;
  std::size_t map_size_ = 0;
  std::vector<std::uint8_t> copy_;
};

}  // namespace caracal::common::io
