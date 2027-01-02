"""Compact, exact joint postings for one serial stream of accepted IDs."""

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

__all__ = ["built", "Index", "array_bytes"]
_HERE = Path(__file__).resolve().parent
_Output = ct.c_uint32 * 44


def array_bytes(capacity):
    """Persistent arrays alone, including the 256 arrival slots. No allocation."""
    require(type(capacity) is int and 4 + TARGETS <= capacity <= START + TARGETS,
            "invalid stream capacity")
    return 12*capacity + 16*(capacity//4)


class _Library:
    def __init__(self, path):
        # Hold the GIL for native calls, including the borrowed NumPy prefix.
        lib = ct.PyDLL(str(path))
        handle, word = ct.c_void_p, ct.c_uint32
        for name, args, result in (
            ("create", [handle, ct.c_size_t, ct.POINTER(handle)], ct.c_int),
            ("destroy", [handle], None),
            ("position", [handle], word),
            ("capacity", [handle], word),
            ("storage", [handle], ct.c_size_t),
            ("append", [handle, word], ct.c_int),
            ("lookup", [handle, word, word, word, ct.POINTER(word)], ct.c_int),
        ):
            fn = getattr(lib, "joint_" + name)
            fn.argtypes, fn.restype = args, result
            setattr(self, name, fn)
        require((START, TARGETS, LIMIT) == (524032, 256, 248070), "unexpected token contract")

    def index(self, prefix):
        return Index(prefix, library=self)


@contextmanager
def built(*, parent=None, collisions=False):
    """Compile a fresh local library. The forced-collision mode is for testing only."""
    require(type(collisions) is bool, "invalid collision mode")
    with TemporaryDirectory(dir=parent, prefix="joint-") as tmp:
        folder = Path(tmp).resolve()
        output = folder / "postings.so"
        flags = ["-DJOINT_ONE_BUCKET"] if collisions else []
        run([*CXX, *flags, "-fPIC", "-shared", _HERE / "index.cpp", "-o", output],
            check=True, env=dict(os.environ, TMPDIR=str(folder)))
        yield _Library(output)


def _row(out, start, size):
    n = out[start]
    if not n:
        return ()
    fields = iter(out[start+1:start+1+size*n])
    return tuple(zip(*([fields]*size), strict=True))


class Index:
    """One owner, one accepted prefix. Do not call, reset or close concurrently."""

    def __init__(self, prefix, *, library):
        require(type(library) is _Library, "use built() for a fresh library")
        self._lib = library
        self._out = _Output()
        self._free = None
        self.reset(prefix)

    def __getstate__(self):
        raise TypeError("an index owns its native handle and cannot be copied")

    @property
    def _handle(self):
        if self._free is None or not self._free.alive:
            raise RuntimeError("index is closed")
        return self._ptr

    @property
    def position(self):
        return self._lib.position(self._handle)

    @property
    def capacity(self):
        return self._lib.capacity(self._handle)

    @property
    def array_bytes(self):
        return array_bytes(self.capacity)

    @property
    def storage_bytes(self):
        """Arrays, C++ control and reusable output. Excludes Python and allocator costs."""
        return self._lib.storage(self._handle) + ct.sizeof(self._out)

    @property
    def last_probes(self):
        """Bucket nodes examined by the last lookup in 1, 2, 3, 4 order."""
        _ = self._handle
        return tuple(self._out[40:])

    def reset(self, prefix):
        """Replace the prefix and reset the 256-arrival budget on success only."""
        if self._free is not None and not self._free.alive:
            raise RuntimeError("index is closed")
        require(type(prefix) is np.ndarray and prefix.dtype == np.dtype("<u4")
                and prefix.ndim == 1 and 4 <= len(prefix) <= START, "invalid prefill")
        ids = np.require(prefix, dtype="=u4", requirements=("C", "A"))
        ptr = ct.c_void_p()
        status = self._lib.create(ids.ctypes.data, len(ids), ct.byref(ptr))
        if status == 2:
            raise MemoryError("joint postings allocation failed")
        require(status == 0, "invalid prefill ID")
        try:
            require(self._lib.storage(ptr) == array_bytes(len(ids)+TARGETS) + 24,
                    "unexpected native layout")
            release = weakref.finalize(self, self._lib.destroy, ptr)
        except BaseException:
            self._lib.destroy(ptr)
            raise
        if self._free is not None:
            self._free()
        self._ptr, self._free = ptr, release
        ct.memset(self._out, 0, ct.sizeof(self._out))

    def _read(self, left, short_left, short_only):
        require(type(left) is type(short_left) is int and 0 <= left <= short_left <= START+TARGETS,
                "invalid crop")
        out = self._out
        require(not self._lib.lookup(self._handle, left, short_left, short_only, out),
                "crop past visible IDs")
        return _row(out, 0, 3), (_row(out, 13, 2), _row(out, 22, 2), _row(out, 31, 2))

    def lookup(self, left=0, *, short_left=None):
        """Return (exact, short). An exact hit closes all three short-key searches."""
        return self._read(left, left if short_left is None else short_left, 0)

    def short(self, left=0):
        """Read only short postings, e.g. under a separately supplied intact gate."""
        return self._read(left, left, 1)[1]

    def append(self, y):
        require(not self._lib.append(self._handle, token(y)), "too many accepted IDs")

    def close(self):
        self._free()

    def __enter__(self):
        _ = self._handle
        return self

    def __exit__(self, *exc):
        self.close()
