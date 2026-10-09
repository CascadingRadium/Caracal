#include "src/io/bytes.hpp"

namespace caracal::io {

ByteWriter::ByteWriter(std::size_t size) : bytes_(size) {}

void ByteWriter::PutRaw(const void* src, std::size_t n) {
  std::memcpy(bytes_.data() + pos_, src, n);
  pos_ += n;
}

void ByteReader::GetRaw(void* dst, std::size_t n) {
  if (bytes_.size() - pos_ < n) {
    throw std::invalid_argument("ByteReader: bytes are truncated");
  }
  std::memcpy(dst, bytes_.data() + pos_, n);
  pos_ += n;
}

}  // namespace caracal::io
