"""Experimental CPU-only FP32 score paths for the 160-byte mixed archive."""

import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np

from rate_archive import codec

__all__ = ("Engine", "Packed")
CPP_SHA256 = "eaaad6053f9e126323f18755d366db1b565b3305da5555b1dfdf9793735e1402"
CXX = ("g++", "-std=c++17", "-O3", "-mavx512f", "-fno-fast-math", "-ffp-contract=off",
       "-Wall", "-Wextra", "-Werror", "-pedantic", "-fPIC", "-shared")


@dataclass(frozen=True, slots=True, eq=False, init=False, repr=False)
class Packed:
    """Replace event-major bytes by blocks of 64, padded with zero codes."""

    events: int
    _data: np.ndarray

    def __init__(self, codes):
        if (type(codes) is not np.ndarray or codes.dtype != np.uint8 or codes.ndim != 2
                or not len(codes) or codes.shape[1] != 160):
            raise ValueError("expected a nonempty 160-byte M archive")
        blocks, tail = divmod(len(codes), 64)
        data = np.empty((blocks + bool(tail), 160, 64), np.uint8)
        data[:blocks] = codes[:blocks*64].reshape(blocks, 64, 160).transpose(0, 2, 1)
        if tail:
            data[-1, :, :tail] = codes[-tail:].T
            data[-1, :, tail:] = 0
        frozen = np.frombuffer(data.tobytes(), np.uint8).reshape(data.shape)
        object.__setattr__(self, "events", len(codes))
        object.__setattr__(self, "_data", frozen)

    @property
    def nbytes(self):
        return self._data.nbytes


def _library():
    source = Path(__file__).with_name("nibble.cpp").read_bytes()
    if sha256(source).hexdigest() != CPP_SHA256:
        raise RuntimeError("unexpected kernel source")
    flags = [line.split() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("flags")]
    if not flags or not all("avx512f" in row for row in flags):
        raise RuntimeError("requires Linux with AVX-512F")
    with TemporaryDirectory(prefix="nibble-demo-") as root:
        directory = Path(root).resolve()
        output = directory / "nibble.so"
        run([*CXX, "-x", "c++", "-", "-o", output], check=True, input=source,
            env=dict(os.environ, TMPDIR=str(directory)))
        lib = ct.PyDLL(str(output))
    size = ct.c_size_t
    flags = ("C_CONTIGUOUS", "ALIGNED")
    data = np.ctypeslib.ndpointer(np.uint8, ndim=3, flags=flags)
    high = np.ctypeslib.ndpointer(np.float32, shape=(160, 16), flags=flags)
    low = np.ctypeslib.ndpointer(np.float32, shape=(320, 4), flags=flags)
    direction = np.ctypeslib.ndpointer(np.float32, shape=(1, 480), flags=flags)
    out = np.ctypeslib.ndpointer(np.float32, ndim=2, flags=flags + ("WRITEABLE",))
    inputs = [size, data, size, high, low]
    lib.nibble_one.argtypes = inputs + [direction, ct.c_float, out, size]
    lib.nibble_tile.argtypes = inputs + [out, size]
    lib.nibble_one.restype = lib.nibble_tile.restype = ct.c_int
    return lib


class Engine:
    """One local build. Each call performs its own projection and lookup work."""

    __slots__ = ("_lib",)

    def __init__(self):
        self._lib = None

    def __enter__(self):
        if self._lib is not None:
            raise RuntimeError("already active")
        self._lib = _library()
        return self

    def __exit__(self, *exc):
        self._lib = None

    def scores(self, book, packed, q, *, tile=512):
        if self._lib is None:
            raise RuntimeError("open the engine before use")
        if (type(book) is not codec.Book or book.name != "M" or type(packed) is not Packed
                or packed._data.shape != ((packed.events+63)//64, 160, 64)
                or type(tile) is not int or not 64 <= tile <= 4096 or tile % 64):
            raise ValueError("expected an M archive and a bounded whole-block tile")
        # Retain the full original FP64 query projection. Round the scaled
        # direction and bias once to FP32, before lookup or tiled multiplication.
        directions, offsets = codec._query(book, q)
        directions /= 640
        offsets /= 640
        projected = np.empty((len(q), 481), np.float32)
        projected[:, :480] = directions
        projected[:, 480:] = offsets
        del directions, offsets
        high, low = (b.levels for b in book.blocks)
        data = packed._data
        n = len(data)*64
        if len(q) == 1:
            out = np.empty((1, n), np.float32)
            status = self._lib.nibble_one(n, data, data.nbytes, high, low,
                                          projected[:, :480], float(projected[0, 480]),
                                          out, out.nbytes)
            if status:
                raise RuntimeError("invalid single-query layout")
            out = out[:, :packed.events]
        else:
            out = np.empty((len(q), packed.events), np.float32)
            scratch = np.empty(481 * min(tile, n), np.float32)
            for start in range(0, n, tile):
                codes = data[start//64:(start+tile)//64]
                width = len(codes) * 64
                # The final coordinate incorporates the mean in the same
                # matrix product. No full decoded history persists.
                z = scratch[:481*width].reshape(481, width)
                keys = z[:480]
                z[480].fill(1.)
                status = self._lib.nibble_tile(width, codes, codes.nbytes, high, low,
                                               keys, keys.nbytes)
                if status:
                    raise RuntimeError("invalid tile layout")
                dest = out[:, start:start+width]
                np.matmul(projected, z[:, :dest.shape[1]], out=dest)
            del z, keys, scratch
        if not np.isfinite(out).all():
            raise ValueError("nonfinite FP32 result")
        return out
