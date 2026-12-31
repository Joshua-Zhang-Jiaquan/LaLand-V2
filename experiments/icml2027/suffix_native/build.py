"""Local build commands shared by the synthetic tests and benchmark."""

from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CXX = ("g++", "-std=c++17", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror", "-pedantic")


def binding(directory, *, collisions=False):
    path = Path(directory) / ("all_collide.so" if collisions else "index.so")
    define = ["-DSUFFIX_FORCE_COLLISIONS"] if collisions else []
    subprocess.run(
        [*CXX, *define, "-fPIC", "-shared", HERE / "binding.cpp", "-o", path], check=True
    )
    return path


def benchmark(directory):
    path = Path(directory) / "bench"
    subprocess.run([*CXX, HERE / "benchmark.cpp", "-o", path], check=True)
    return path
