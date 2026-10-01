// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace caracal::io {

// A whole file mapped read-only into memory (POSIX mmap). Pages are loaded
// from disk on first access, not at construction, so mapping a large file is
// cheap until its bytes are read. The mapping lasts until destruction.
//
// The file must not be modified or truncated while mapped. Move-only.
class MappedFile {
 public:
  // Maps the file at `path`. Throws std::runtime_error if it cannot be opened
  // or mapped. An empty file maps to an empty span.
  explicit MappedFile(const std::filesystem::path& path);

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  ~MappedFile();

  // The file's bytes. The address is page-aligned.
  [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
    return {static_cast<const std::uint8_t*>(addr_), size_};
  }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void Unmap() noexcept;

  void* addr_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace caracal::io
