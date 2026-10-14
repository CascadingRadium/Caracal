"""Compiler flags shared by Caracal's own C++ targets."""
CARACAL_COPTS = [
    "-std=gnu++23",
    "-Wall",
    "-Wextra",
    "-fopenmp",
]

CARACAL_OPENMP_LINKOPTS = ["-fopenmp"]
