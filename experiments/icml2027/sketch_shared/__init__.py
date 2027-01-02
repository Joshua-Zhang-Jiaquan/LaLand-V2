"""Global lexical and local semantic views over a fixed, append-only stream."""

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

# Share only compiler flags, input bounds and array checks with the frozen index.
from sketch_index import CXX, LIMIT, VOCAB, _capacity, _scalar, _vector

__all__ = ["Index", "storage"]
LOCAL_LIMIT = 4096
CPP_SHA256 = "ad384a18dc4f6109ae0c040e370d1105c8702110e20e3819fd8739b7d2ce1d79"


def _sizes(total, local):
    total, local = _capacity(total), _capacity(local)
    if local > min(total, LOCAL_LIMIT):
        raise ValueError("local capacity must fit the stream and at most 4096 tokens")
    return total, local


def storage(total_capacity, local_capacity):
    """Exact native payload in bytes, including the header and unused slots."""
    total, local = _sizes(total_capacity, local_capacity)
    return 40 + 8 * VOCAB + 32 * (4 * 32768 + 8 * 4096) + 4 * total + 10 * local


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_name("index.cpp").read_bytes()
    if sha256(source).hexdigest() != CPP_SHA256:
        raise RuntimeError("unexpected shared source")
    with TemporaryDirectory(prefix="sketch-shared-") as tmp:
        directory = Path(tmp).resolve()
        path = directory / "index.so"
        run([*CXX, "-x", "c++", "-", "-o", path], input=source, check=True,
            env=dict(os.environ, TMPDIR=str(directory)))
        # Keep the GIL while native code borrows NumPy input and output buffers.
        lib = ct.PyDLL(str(path))
    ptr, word, code, size = ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_size_t
    flag = ct.c_int
    for name, args, result in (
        ("storage", [word, word], size),
        ("create", [word, word], ptr),
        ("destroy", [ptr], None),
        ("position", [ptr], word),
        ("past", [ptr, ptr, size], ct.c_int),
        ("append", [ptr, word, code], ct.c_int),
        ("extend", [ptr, ptr, ptr, size], ct.c_int),
        ("lexical", [ptr, flag, ptr], None),
        ("first", [ptr, code, ptr], None),
        ("second", [ptr, code, ptr], None),
        ("evidence", [ptr, flag, ptr, size, code, ptr, ptr, ptr, ptr], ct.c_int),
        ("stats", [ptr, flag, ptr, size, ptr, ptr], ct.c_int),
    ):
        fn = getattr(lib, "shared_" + name)
        fn.argtypes, fn.restype = args, result
    if lib.shared_storage(LIMIT, LOCAL_LIMIT) != storage(LIMIT, LOCAL_LIMIT):
        raise RuntimeError("wrong shared layout")
    return lib


class Index:
    """One writer and two read-only views. Local coordinates start at cut."""

    __slots__ = ("_lib", "_ptr", "_total", "_local", "_free", "_owner", "__weakref__")

    def __init__(self, total_capacity, local_capacity):
        if hasattr(self, "_free"):
            raise RuntimeError("index already initialized")
        self._total, self._local = _sizes(total_capacity, local_capacity)
        self._owner = get_ident()
        self._lib = _library()
        if self._lib.shared_storage(self._total, self._local) != storage(self._total, self._local):
            raise RuntimeError("wrong shared allocation")
        self._ptr = self._lib.shared_create(self._total, self._local)
        if not self._ptr:
            raise MemoryError("shared index allocation failed")
        try:
            self._free = finalize(self, self._lib.shared_destroy, self._ptr)
        except BaseException:
            self._lib.shared_destroy(self._ptr)
            raise

    def __getstate__(self):
        raise TypeError("a native index cannot be copied or serialized")

    @property
    def _handle(self):
        if self._owner != get_ident() or not self._free.alive:
            raise RuntimeError("closed index or wrong owner thread")
        return self._ptr

    @property
    def cut(self):
        return self._total - self._local

    @property
    def position(self):
        return self._lib.shared_position(self._handle)

    @property
    def nbytes(self):
        return self._lib.shared_storage(self._total, self._local) if self._free.alive else 0

    @property
    def global_view(self):
        return _View(self)

    @property
    def local_view(self):
        return _Local(self)

    def extend_past(self, ids):
        """Commit global-only words up to the fixed local boundary."""
        ids = _vector(ids, np.uint32, maximum=self.cut - self.position)
        if self._lib.shared_past(self._handle, ids.ctypes.data, len(ids)):
            raise ValueError("invalid token or past boundary")

    def append(self, word, code):
        """Commit an accepted local word with its pre-emission code."""
        word, code = _scalar(word, VOCAB), _scalar(code, 1 << 64)
        if self._lib.shared_append(self._handle, word, code):
            raise ValueError("outside local range")

    def extend(self, ids, codes):
        """Commit local uint32 words and corresponding uint64 pre-emission codes."""
        ids = _vector(ids, np.uint32, maximum=self._total - self.position)
        codes = _vector(codes, np.uint64, len(ids))
        if self._lib.shared_extend(self._handle, ids.ctypes.data, codes.ctypes.data, len(ids)):
            raise ValueError("invalid token or outside local range")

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


class _View:
    __slots__ = ("_index",)
    _local = False

    def __init__(self, index):
        self._index = index

    @property
    def position(self):
        index = self._index
        return max(0, index.position - index.cut) if self._local else index.position

    def lexical(self):
        """Four newest-first rows for exact suffixes of length 1, 2, 4 and 8."""
        index = self._index
        result = np.empty((4, 8), np.int32)
        index._lib.shared_lexical(index._handle, self._local, result.ctypes.data)
        return result

    def evidence(self, positions, code):
        """Return words, prior codes, suffix lengths and equal-bit counts in view coordinates."""
        index = self._index
        code = _scalar(code, 1 << 64 if self._local else 1)
        positions = _vector(positions, np.int32, maximum=96)
        n = len(positions)
        words = np.empty(n, np.uint32)
        prior = np.empty(n, np.uint64)
        exact = np.empty(n, np.int32)
        agreement = np.empty(n, np.int32)
        if index._lib.shared_evidence(
            index._handle, self._local, positions.ctypes.data, n, code,
            words.ctypes.data, prior.ctypes.data, exact.ctypes.data, agreement.ctypes.data,
        ):
            raise ValueError("expected -1 or a committed view position")
        return words, prior, exact, agreement

    def stats(self, ids):
        """Counts and last positions in this view. Missing words have last position -1."""
        index = self._index
        ids = _vector(ids, np.uint32)
        counts = np.empty(len(ids), np.uint32)
        last = np.empty(len(ids), np.int32)
        if index._lib.shared_stats(index._handle, self._local, ids.ctypes.data, len(ids),
                                   counts.ctypes.data, last.ctypes.data):
            raise ValueError("invalid token")
        return counts, last


class _Local(_View):
    __slots__ = ()
    _local = True

    def first(self, code):
        """Four lexical rows and four semantic rows."""
        index = self._index
        key = _scalar(code, 1 << 64)
        result = np.empty((8, 8), np.int32)
        index._lib.shared_first(index._handle, key, result.ctypes.data)
        return result

    def second(self, code):
        """Four semantic rows using the rotated code slices."""
        index = self._index
        key = _scalar(code, 1 << 64)
        result = np.empty((4, 8), np.int32)
        index._lib.shared_second(index._handle, key, result.ctypes.data)
        return result
