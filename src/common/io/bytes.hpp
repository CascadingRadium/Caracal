#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace caracal::common::io {

class ByteWriter {
 public:
  explicit ByteWriter(std::size_t size);

  template <typename T>
  void Put(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    PutRaw(&value, sizeof(T));
  }

  template <typename T>
  void PutAll(std::span<const T> values) {
    static_assert(std::is_trivially_copyable_v<T>);
    PutRaw(values.data(), values.size_bytes());
  }

  std::vector<std::uint8_t> Take() && { return std::move(bytes_); }

 private:
  void PutRaw(const void* src, std::size_t n);

  std::vector<std::uint8_t> bytes_;
  std::size_t pos_ = 0;
};

class ByteReader {
 public:
  explicit ByteReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

  template <typename T>
  T Get() {
    static_assert(std::is_trivially_copyable_v<T>);
    T value;
    GetRaw(&value, sizeof(T));
    return value;
  }

  template <typename T>
  void GetAll(std::span<T> out) {
    static_assert(std::is_trivially_copyable_v<T>);
    GetRaw(out.data(), out.size_bytes());
  }

 private:
  void GetRaw(void* dst, std::size_t n);

  std::span<const std::uint8_t> bytes_;
  std::size_t pos_ = 0;
};

}  // namespace caracal::common::io
