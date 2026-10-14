#include "src/common/io/bytes.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::exit(1);                                                         \
    }                                                                       \
  } while (false)

using caracal::common::io::ByteReader;
using caracal::common::io::ByteWriter;

template <typename F>
bool Throws(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void TestRoundTrip() {
  const std::array<float, 3> floats = {1.5f, -2.25f, 3.0f};
  ByteWriter writer(4 + 8 + sizeof(floats));
  writer.Put<std::uint32_t>(0xDEADBEEF);
  writer.Put<std::uint64_t>(0x0123456789ABCDEFULL);
  writer.PutAll(std::span<const float>(floats));
  const std::vector<std::uint8_t> bytes = std::move(writer).Take();
  CHECK(bytes.size() == 4 + 8 + sizeof(floats));

  ByteReader reader(bytes);
  CHECK(reader.Get<std::uint32_t>() == 0xDEADBEEF);
  CHECK(reader.Get<std::uint64_t>() == 0x0123456789ABCDEFULL);
  std::array<float, 3> out{};
  reader.GetAll(std::span<float>(out));
  CHECK(out == floats);
}

void TestHostByteOrderLayout() {
  ByteWriter writer(4);
  writer.Put<std::uint32_t>(0x04030201);
  const auto bytes = std::move(writer).Take();
  CHECK(bytes.size() == 4);
  if (std::endian::native == std::endian::little) {
    CHECK(bytes[0] == 0x01 && bytes[3] == 0x04);
  }
}

void TestEmptyBuffer() {
  ByteWriter writer(0);
  CHECK(std::move(writer).Take().empty());
  ByteReader reader(std::span<const std::uint8_t>{});
  reader.GetAll(std::span<std::uint32_t>{});  // zero bytes is fine
  CHECK(Throws([&] { reader.Get<std::uint8_t>(); }));
}

void TestTruncatedGetThrows() {
  const std::vector<std::uint8_t> bytes(6, 0xAB);
  ByteReader reader(bytes);
  CHECK(reader.Get<std::uint32_t>() == 0xABABABAB);
  CHECK(Throws([&] { reader.Get<std::uint32_t>(); }));  // only 2 left
  CHECK(Throws([&] {
    std::array<std::uint8_t, 3> out{};
    reader.GetAll(std::span<std::uint8_t>(out));
  }));
  // A failed read consumes nothing.
  CHECK(reader.Get<std::uint16_t>() == 0xABAB);
  CHECK(Throws([&] { reader.Get<std::uint8_t>(); }));
}

}  // namespace

int main() {
  TestRoundTrip();
  TestHostByteOrderLayout();
  TestEmptyBuffer();
  TestTruncatedGetThrows();
  std::puts("bytes_test: OK");
  return 0;
}
