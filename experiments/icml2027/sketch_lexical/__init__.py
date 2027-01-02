"""Fixed-capacity lexical lookup compatible with sketch_trial mode L."""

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
CPP_SHA256 = "d22338339800dd2bc02c693f41a8dcc9af2985c75abd69c605dafb99010a37eb"


def storage(max_length=LIMIT):
    """Native bytes including the header, token buffer and all fixed arrays."""
    return 16 + 4 * _capacity(max_length) + 8 * VOCAB + 4 * 32768 * 8 * 4


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_name("index.cpp").read_bytes()
    if sha256(source).hexdigest() != CPP_SHA256:
        raise RuntimeError("unexpected lexical source")
    with TemporaryDirectory(prefix="sketch-lexical-") as tmp:
        directory = Path(tmp).resolve()
        path = directory / "index.so"
        run([*CXX, "-x", "c++", "-", "-o", path], input=source, check=True,
            env=dict(os.environ, TMPDIR=str(directory)))
        # Keep the GIL while native code borrows NumPy input and output buffers.
        lib = ct.PyDLL(str(path))
    ptr, word, size = ct.c_void_p, ct.c_uint32, ct.c_size_t
    for name, args, result in (
        ("storage", [word], size),
        ("create", [word], ptr),
        ("destroy", [ptr], None),
        ("position", [ptr], word),
        ("append", [ptr, word], ct.c_int),
        ("extend", [ptr, ptr, size], ct.c_int),
        ("lookup", [ptr, ptr], None),
        ("evidence", [ptr, ptr, size, ptr, ptr, ptr], ct.c_int),
        ("stats", [ptr, ptr, size, ptr, ptr], ct.c_int),
    ):
        fn = getattr(lib, "lex_" + name)
        fn.argtypes, fn.restype = args, result
    if lib.lex_storage(LIMIT) != storage():
        raise RuntimeError("wrong lexical layout")
    return lib


class Index:
    """One append-only stream. Code arguments must be zero and are never stored."""

    __slots__ = ("_lib", "_ptr", "_capacity", "_free", "_owner", "__weakref__")

    def __init__(self, max_length=LIMIT):
        if hasattr(self, "_free"):
            raise RuntimeError("index already initialized")
        self._capacity = _capacity(max_length)
        self._owner = get_ident()
        self._lib = _library()
        if self._lib.lex_storage(self._capacity) != storage(self._capacity):
            raise RuntimeError("wrong lexical allocation")
        self._ptr = self._lib.lex_create(self._capacity)
        if not self._ptr:
            raise MemoryError("lexical index allocation failed")
        try:
            self._free = finalize(self, self._lib.lex_destroy, self._ptr)
        except BaseException:
            self._lib.lex_destroy(self._ptr)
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
        return self._lib.lex_position(self._handle)

    @property
    def nbytes(self):
        return self._lib.lex_storage(self._capacity) if self._free.alive else 0

    def append(self, word, code):
        _scalar(code, 1)
        word = _scalar(word, VOCAB)
        if self._lib.lex_append(self._handle, word):
            raise ValueError("capacity exceeded")

    def extend(self, ids, codes):
        """Commit a checked uint32 vector with a matching all-zero uint64 vector."""
        ids = _vector(ids, np.uint32, maximum=self._capacity - self.position)
        # No native pointer is needed for codes. Keep even a broadcast zero strided.
        if not isinstance(codes, np.ndarray) or np.ma.isMaskedArray(codes) or codes.dtype != np.uint64:
            raise TypeError("expected uint64 placeholder codes")
        if codes.shape != ids.shape or np.any(np.asarray(codes)):
            raise ValueError("expected one zero code per token")
        if self._lib.lex_extend(self._handle, ids.ctypes.data, len(ids)):
            raise ValueError("invalid token or capacity exceeded")

    def lexical(self):
        """Return independent int32[4,8] rows for suffix lengths 1, 2, 4 and 8."""
        result = np.empty((4, 8), np.int32)
        self._lib.lex_lookup(self._handle, result.ctypes.data)
        return result

    def evidence(self, positions, code):
        """Resolve committed positions and reproduce the zero-code agreement convention."""
        _scalar(code, 1)
        positions = _vector(positions, np.int32, maximum=96)
        n = len(positions)
        words = np.empty(n, np.uint32)
        exact = np.empty(n, np.int32)
        agreement = np.empty(n, np.int32)
        if self._lib.lex_evidence(self._handle, positions.ctypes.data, n, words.ctypes.data,
                                  exact.ctypes.data, agreement.ctypes.data):
            raise ValueError("expected -1 or a committed position")
        return words, np.zeros(n, np.uint64), exact, agreement

    def stats(self, ids):
        """Return counts and latest positions, including repeated input IDs."""
        ids = _vector(ids, np.uint32)
        counts = np.empty(len(ids), np.uint32)
        last = np.empty(len(ids), np.int32)
        if self._lib.lex_stats(self._handle, ids.ctypes.data, len(ids),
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
