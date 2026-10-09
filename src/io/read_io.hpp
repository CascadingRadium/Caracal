// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace caracal::io {

enum class ReadMode {
  kCopy,  // read the whole file into heap memory
  kMap,   // map it read-only (POSIX mmap): pages load on first access
};

// A whole file held in memory, read-only (WriteIO writes). The bytes stay
// valid until destruction. Move-only.
//
// kMap makes opening a large file cheap until its bytes are read. The file
// must not be modified or truncated while mapped.
class ReadIO {
 public:
  // Throws std::runtime_error if the file cannot be opened, read or mapped.
  // An empty file gives an empty span in either mode.
  explicit ReadIO(const std::filesystem::path& path,
                  ReadMode mode = ReadMode::kCopy);

  ReadIO(const ReadIO&) = delete;
  ReadIO& operator=(const ReadIO&) = delete;
  ReadIO(ReadIO&& other) noexcept;
  ReadIO& operator=(ReadIO&& other) noexcept;
  ~ReadIO();

  // The file's bytes. When mapped() the address is page-aligned.
  [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
    if (map_addr_ != nullptr) {
      return {static_cast<const std::uint8_t*>(map_addr_), map_size_};
    }
    return copy_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return bytes().size(); }
  [[nodiscard]] bool mapped() const noexcept { return map_addr_ != nullptr; }

 private:
  void Map(const std::filesystem::path& path);
  void Copy(const std::filesystem::path& path);
  void Unmap() noexcept;

  void* map_addr_ = nullptr;  // null when copied, or when the file is empty
  std::size_t map_size_ = 0;
  std::vector<std::uint8_t> copy_;
};

}  // namespace caracal::io
