# SPDX-License-Identifier: Apache-2.0
"""Compiler flags shared by Caracal's own C++ targets."""

# gnu++23, not c++23: YACL's int128.h static_asserts that __int128 is an
# integral type, which GCC only grants in the GNU dialects. Target copts come
# after the global --cxxopt=-std=c++17 in .bazelrc, so this overrides it for
# Caracal code only; dependencies are still built as C++17.
CARACAL_COPTS = [
    "-std=gnu++23",
    "-Wall",
    "-Wextra",
]
