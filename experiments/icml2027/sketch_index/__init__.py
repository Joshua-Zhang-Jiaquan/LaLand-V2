"""Bounded lookup of committed token positions using lexical and 64-bit context keys."""

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from threading import get_ident
from weakref import finalize

import numpy as np

__all__ = ["Index", "storage", "array_bytes"]
LIMIT, VOCAB = 524288, 248070
CPP_SHA256 = "8e7af83822288b8f4f8831f78ca654889449ac8a843ea7782cd96eaf27d58464"
CXX = ("g++", "-std=c++17", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
       "-pedantic", "-fPIC", "-shared")


def _scalar(x, limit):
    if type(x) is not int and not isinstance(x, np.integer):
        raise TypeError("expected an integer")
    x = int(x)
    if not 0 <= x < limit:
        raise ValueError("integer out of range")
    return x


def _capacity(x):
    x = _scalar(x, LIMIT + 1)
    if not x:
        raise ValueError("positive capacity required")
    return x


def array_bytes(max_length=LIMIT):
    """Exact byte count of all persistent arrays, including unused slots."""
    return 12 * _capacity(max_length) + 8 * VOCAB + 8 * 4 * (4 * 32768 + 8 * 4096)


def storage(max_length=LIMIT):
    """Native payload including the 24-byte control block. No allocation."""
    return array_bytes(max_length) + 24


@lru_cache(maxsize=1)
def _library():
    # Compile the checked bytes in one private directory. Keep only the loaded
    # module, never a cache path or binary in the source tree.
    source = Path(__file__).with_name("index.cpp").read_bytes()
    if sha256(source).hexdigest() != CPP_SHA256:
        raise RuntimeError("unexpected native source")
    with TemporaryDirectory(prefix="sketch-") as tmp:
        folder = Path(tmp).resolve()
        output = folder / "index.so"
        run([*CXX, "-x", "c++", "-", "-o", output], input=source,
            check=True, env=dict(os.environ, TMPDIR=str(folder)))
        # Hold the GIL across native calls on borrowed, aligned NumPy arrays.
        lib = ct.PyDLL(str(output))
    ptr, word, code, size = ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_size_t
    for name, args, result in (
        ("storage", [word], size),
        ("create", [word], ptr),
        ("destroy", [ptr], None),
        ("position", [ptr], word),
        ("lexical", [ptr, ptr], None),
        ("first", [ptr, code, ptr], None),
        ("second", [ptr, code, ptr], None),
        ("append", [ptr, word, code], ct.c_int),
        ("extend", [ptr, ptr, ptr, size, ptr, ptr, ptr], ct.c_int),
        ("evidence", [ptr, ptr, size, code, ptr, ptr, ptr, ptr], ct.c_int),
        ("stats", [ptr, ptr, size, ptr, ptr], ct.c_int),
    ):
        fn = getattr(lib, "sketch_" + name)
        fn.argtypes, fn.restype = args, result
    if lib.sketch_storage(LIMIT) != storage():
        raise RuntimeError("wrong native layout")
    return lib


def _vector(x, dtype, n=None, *, maximum=None):
    if not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x):
        raise TypeError("expected a plain NumPy array")
    x = np.asarray(x)
    if x.dtype != np.dtype(dtype):
        raise TypeError("wrong integer type or byte order")
    if x.ndim != 1 or (n is not None and len(x) != n):
        raise ValueError("expected aligned one-dimensional inputs of equal length")
    if maximum is not None and len(x) > maximum:
        raise ValueError("too many positions")
    return np.require(x, requirements=("C", "A"))


class Index:
    """One owner and one append-only stream. Queries return independent copies."""

    __slots__ = ("_lib", "_ptr", "_capacity", "_free", "_owner", "__weakref__")

    def __init__(self, max_length=LIMIT):
        if hasattr(self, "_free"):
            raise RuntimeError("index already initialized")
        self._capacity = _capacity(max_length)
        self._owner = get_ident()
        self._lib = _library()
        if self._lib.sketch_storage(self._capacity) != storage(self._capacity):
            raise RuntimeError("wrong native allocation")
        self._ptr = self._lib.sketch_create(self._capacity)
        if not self._ptr:
            raise MemoryError("index allocation failed")
        try:
            self._free = finalize(self, self._lib.sketch_destroy, self._ptr)
        except BaseException:
            self._lib.sketch_destroy(self._ptr)
            raise

    def __getstate__(self):
        raise TypeError("a native index cannot be copied or serialized")

    @property
    def _handle(self):
        if self._owner != get_ident() or not self._free.alive:
            raise RuntimeError("closed index or wrong owner thread")
        return self._ptr

    @property
    def position(self):
        """Number of committed tokens. The next append uses this position."""
        return self._lib.sketch_position(self._handle)

    @property
    def max_length(self):
        return self._capacity

    @property
    def nbytes(self):
        return self._lib.sketch_storage(self._capacity) if self._free.alive else 0

    @property
    def array_bytes(self):
        return array_bytes(self._capacity) if self._free.alive else 0

    storage_bytes = nbytes
    capacity = max_length

    def lexical(self):
        """Return the four lexical rows without looking up semantic buckets."""
        result = np.empty((4, 8), np.int32)
        self._lib.sketch_lexical(self._handle, result.ctypes.data)
        return result

    def first(self, code):
        """Return four lexical and four semantic rows, newest first within a row."""
        key = _scalar(code, 1 << 64)
        result = np.empty((8, 8), np.int32)
        self._lib.sketch_first(self._handle, key, result.ctypes.data)
        return result

    def second(self, code):
        """Return four semantic rows for the second query without changing state."""
        key = _scalar(code, 1 << 64)
        result = np.empty((4, 8), np.int32)
        self._lib.sketch_second(self._handle, key, result.ctypes.data)
        return result

    def append(self, word, code):
        """Commit an observed word with the context code from before emission."""
        word, code = _scalar(word, VOCAB), _scalar(code, 1 << 64)
        if self._lib.sketch_append(self._handle, word, code):
            raise ValueError("capacity exceeded")

    def _feed(self, ids, codes, trace, second_codes):
        ids = _vector(ids, np.uint32)
        n = len(ids)
        if n > self._capacity - self.position:
            raise ValueError("capacity exceeded")
        codes = _vector(codes, np.uint64, n)
        one = np.empty((n, 8, 8), np.int32) if trace else None
        two = queries = None
        if second_codes is not None:
            queries = _vector(second_codes, np.uint64, n)
            two = np.empty((n, 4, 8), np.int32)
        if self._lib.sketch_extend(
            self._handle, ids.ctypes.data, codes.ctypes.data, n,
            one.ctypes.data if trace else None, queries.ctypes.data if two is not None else None,
            two.ctypes.data if two is not None else None,
        ):
            raise ValueError("invalid token or capacity exceeded")
        return (one, two) if two is not None else one

    def extend(self, ids, codes):
        """Commit uint32[n] token IDs and uint64[n] pre-emission codes."""
        self._feed(ids, codes, False, None)

    def trace(self, ids, codes, second_codes=None):
        """Query before each append. Only codes enter the index, never second_codes."""
        return self._feed(ids, codes, True, second_codes)

    def evidence(self, positions, code):
        """Resolve up to 96 int32 postings at the current prefix with the original code.

        Return words, prior codes, matching suffix lengths and equal-bit counts.
        Missing postings (-1) receive zero in every output.
        """
        positions = _vector(positions, np.int32, maximum=96)
        query = _scalar(code, 1 << 64)
        n = len(positions)
        words = np.empty(n, np.uint32)
        prior = np.empty(n, np.uint64)
        exact = np.empty(n, np.int32)
        agreement = np.empty(n, np.int32)
        if self._lib.sketch_evidence(
            self._handle, positions.ctypes.data, n, query, words.ctypes.data,
            prior.ctypes.data, exact.ctypes.data, agreement.ctypes.data,
        ):
            raise ValueError("expected -1 or a committed position")
        return words, prior, exact, agreement

    def stats(self, words):
        """Return independent uint32 counts and int32 latest positions in input order."""
        words = _vector(words, np.uint32)
        counts = np.empty(len(words), np.uint32)
        last = np.empty(len(words), np.int32)
        if self._lib.sketch_stats(self._handle, words.ctypes.data, len(words),
                                  counts.ctypes.data, last.ctypes.data):
            raise ValueError("invalid token")
        return counts, last

    def close(self):
        if self._free.alive:
            if self._owner != get_ident():
                raise RuntimeError("wrong owner thread")
            self._free()

    def __enter__(self):
        _ = self._handle
        return self

    def __exit__(self, *exc):
        self.close()
