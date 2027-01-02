"""Explicit local C++17 builds and a serial backoff_state.lookup.Index adapter."""

from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import weakref

import numpy as np

from backoff_state import START, TARGETS, token
from copy_path import LIMIT, require
from suffix_native.build import CXX

__all__ = ["built", "Index"]
HERE = Path(__file__).resolve().parent
ARRAY_BYTES = 8 << 20
_Output = ct.c_uint32 * 27


class _Library:
    def __init__(self, path):
        # Keep the GIL while borrowing the caller's array in the prefill call.
        lib = ct.PyDLL(str(path))
        handle, word = ct.c_void_p, ct.c_uint32
        for name, args, result in (
            ("create", [handle, ct.c_size_t, ct.POINTER(handle)], ct.c_int),
            ("destroy", [handle], None),
            ("position", [handle], word),
            ("storage", [], ct.c_size_t),
            ("append", [handle, word], ct.c_int),
            ("lookup", [handle, word, ct.POINTER(word)], ct.c_int),
        ):
            fn = getattr(lib, "short_" + name)
            fn.argtypes, fn.restype = args, result
            setattr(self, name, fn)
        require((START, TARGETS, LIMIT) == (524032, 256, 248070)
                and self.storage() == ARRAY_BYTES + 8, "unexpected short index layout")

    def index(self, prefix):
        """Single-argument factory compatible with backoff_state.lookup.verified."""
        return Index(prefix, library=self)


@contextmanager
def built(*, parent=None, collisions=False):
    """Compile once per context in a new private directory. No cached binaries."""
    require(type(collisions) is bool, "invalid collision mode")
    with TemporaryDirectory(dir=parent, prefix="short-") as tmp:
        directory = Path(tmp).resolve()
        dest = directory / "postings.so"
        flags = ["-DSHORT_ONE_BUCKET"] if collisions else []
        run([*CXX, *flags, "-fPIC", "-shared", HERE / "index.cpp", "-o", dest],
            check=True, env=dict(os.environ, TMPDIR=str(directory)))
        yield _Library(dest)


def _row(out, offset):
    n = out[offset]
    if not n:
        return ()
    fields = iter(out[offset+1:offset+1+2*n])
    return tuple(zip(fields, fields, strict=True))


class Index:
    """Single-owner reader. Reset replaces the entire accepted prefix on success."""

    def __init__(self, prefix, *, library):
        require(type(library) is _Library, "use built() for a fresh library")
        self._lib = library
        self._out = _Output()
        self._free = None
        self.reset(prefix)

    @property
    def _handle(self):
        if self._free is None or not self._free.alive:
            raise RuntimeError("index is closed")
        return self._ptr

    @property
    def position(self):
        return self._lib.position(self._handle)

    @property
    def storage_bytes(self):
        """Fixed C++ object and reusable result array, excluding Python objects."""
        return self._lib.storage() + ct.sizeof(self._out)

    def reset(self, prefix):
        if self._free is not None and not self._free.alive:
            raise RuntimeError("index is closed")
        require(type(prefix) is np.ndarray and prefix.dtype == np.dtype("<u4")
                and prefix.ndim == 1 and 4 <= len(prefix) <= START, "invalid prefill")
        ids = np.require(prefix, dtype="=u4", requirements=("C", "A"))
        ptr = ct.c_void_p()
        status = self._lib.create(ids.ctypes.data, len(ids), ct.byref(ptr))
        if status == 2:
            raise MemoryError("short index allocation failed")
        require(status == 0, "invalid prefill ID")
        try:
            release = weakref.finalize(self, self._lib.destroy, ptr)
        except BaseException:
            self._lib.destroy(ptr)
            raise
        if self._free is not None:
            self._free()
        self._ptr, self._free = ptr, release

    def lookup(self, left=0):
        """Return three newest-first lists, optionally cropping the key starts."""
        require(type(left) is int and 0 <= left <= START + TARGETS, "invalid left edge")
        out = self._out
        require(not self._lib.lookup(self._handle, left, out), "left edge past visible IDs")
        return _row(out, 0), _row(out, 9), _row(out, 18)

    def append(self, y):
        require(not self._lib.append(self._handle, token(y)), "too many accepted IDs")

    def close(self):
        self._free()

    def __enter__(self):
        _ = self._handle
        return self

    def __exit__(self, *exc):
        self.close()
