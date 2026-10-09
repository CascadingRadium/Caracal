// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __cplusplus <= 202002L
#error "Caracal requires C++23 (build with -std=gnu++23, see bazel/copts.bzl)"
#endif

#include <cstdint>
#include <filesystem>
#include <span>

namespace caracal::io
{

    // Writes raw bytes to disk, unchanged. Write-only (ReadIO reads) and holds no
    // state.
    class WriteIO
    {
    public:
        WriteIO() = delete;

        // Writes `bytes` to `path`, replacing any existing file. The bytes go to a
        // temporary file next to `path` first and are renamed into place, so a
        // crash never leaves a half-written file at `path`. The parent directory
        // must exist. Throws std::runtime_error on any failure.
        static void Write(const std::filesystem::path &path,
                          std::span<const std::uint8_t> bytes);
    };

} // namespace caracal::io
