"""Opt-in, single-thread CPU byte accumulation for the frozen M archive.

Open one Engine outside a scoring loop. NumPy retains the original full-query
projection, packed lookups, batched matmuls, scaling and final conversion.
The native kernel has no persistent state. It receives only an 80-byte
block of transposed lookup tables, packed keys and independent FP64 sums.
"""

import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np

from rate_archive import codec

__all__ = ("Engine",)
CPP_SHA256 = "af4e338fdd42cc2a6ae22fbf73657811e01e1b0d04327945dfe96e6986d0b689"
CODEC_SHA256 = "125008d90f9a59adf1bd299731c17a8947d3b389abb921d4a293bf365a12437d"
CXX = ("g++", "-std=c++17", "-O3", "-march=native", "-fno-fast-math", "-ffp-contract=off",
       "-Wall", "-Wextra", "-Werror", "-pedantic", "-fPIC", "-shared")


def _library():
    source = Path(__file__).with_name("kernel.cpp").read_bytes()
    if sha256(source).hexdigest() != CPP_SHA256:
        raise RuntimeError("unexpected accumulation source")
    if sha256(Path(codec.__file__).read_bytes()).hexdigest() != CODEC_SHA256:
        raise RuntimeError("unexpected archive codec")
    with TemporaryDirectory(prefix="rate-kernel-") as root:
        directory = Path(root).resolve()
        output = directory / "kernel.so"
        run([*CXX, "-x", "c++", "-", "-o", output], check=True, input=source,
            env=dict(os.environ, TMPDIR=str(directory)))
        # Keep the GIL while borrowing pointers. On Linux the mapping remains
        # valid after unlinking the temporary build directory.
        lib = ct.PyDLL(str(output))
    size = ct.c_size_t
    codes = np.ctypeslib.ndpointer(np.uint8, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    tables = np.ctypeslib.ndpointer(np.float64, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED"))
    sums = np.ctypeslib.ndpointer(np.float64, ndim=2,
                                 flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    lib.rate_add.argtypes = [size, size, size, codes, size, tables, size, sums, size]
    lib.rate_add.restype = ct.c_int
    return lib


class Engine:
    """One scoped, reusable scoring binding. Construction performs no compilation."""

    __slots__ = ("_lib", "_closed")

    def __init__(self):
        self._lib = None
        self._closed = False

    def __enter__(self):
        if self._closed or self._lib is not None:
            raise RuntimeError("cannot reopen an active or closed engine")
        self._lib = _library()
        return self

    def close(self):
        self._lib = None
        self._closed = True

    def __exit__(self, *exc):
        self.close()

    def scores(self, book, codes, q):
        """Return FP32 [queries, events] scores in the codec's byte order."""
        if self._lib is None:
            raise RuntimeError("an open engine is required")
        if (type(book) is not codec.Book or book.name != "M"
                or type(codes) is not np.ndarray or codes.dtype != np.uint8
                or codes.ndim != 2 or not len(codes) or codes.shape[1] != 160):
            raise ValueError("expected a nonempty M archive")
        # Do not change the input layout of q or split it before _query.
        directions, offset = codec._query(book, q)
        bases = tuple(codec._tables(book))
        codes = np.require(codes, requirements=("C", "A"))
        events = len(codes)
        out = np.empty((len(q), events), np.float32)
        for i in range(0, len(q), 32):
            sl = slice(i, i + 32)
            lanes = len(out[sl])
            sums = np.broadcast_to(offset[sl].T, (events, lanes)).copy(order="C")
            for cols, first, lookup in bases:
                parts = directions[sl, cols].reshape(lanes, len(lookup), -1).transpose(1, 0, 2)
                # Same operands, strides and operation as codec.scores. Move
                # the lane dimension only after the original matrix product.
                tables = np.ascontiguousarray((parts @ lookup).transpose(0, 2, 1))
                if tables.shape != (80, 256, lanes):
                    raise RuntimeError("unexpected M lookup layout")
                status = self._lib.rate_add(events, lanes, first, codes, codes.nbytes,
                                            tables, tables.nbytes, sums, sums.nbytes)
                if status:
                    raise RuntimeError(f"native accumulation failed with status {status}")
                del tables
            out[sl] = codec._finish(sums.T)
            del sums
        return out
