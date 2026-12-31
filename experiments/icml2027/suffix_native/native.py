"""Optional C++17 index. Load an explicit locally built library, with no implicit compilation."""

from array import array
import ctypes as ct
from itertools import islice
from pathlib import Path
import weakref


class Library:
    """Load the supplied library once and share it across independent indexes."""

    def __init__(self, path):
        lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        handle = ct.c_void_p
        word = ct.c_uint64
        words = ct.POINTER(word)
        for name, args, result in (
            ("create", [word], handle),
            ("destroy", [handle], None),
            ("position", [handle], word),
            ("storage", [handle], ct.c_size_t),
            ("append", [handle, word], ct.c_int),
            ("extend", [handle, words, ct.c_size_t], ct.c_int),
            ("lookup", [handle, words], ct.c_int),
        ):
            fn = getattr(lib, "suffix_" + name)
            fn.argtypes = args
            fn.restype = result
            setattr(self, name, fn)


def _word(token):
    if type(token) is not int or not 0 <= token < 1 << 64:
        raise ValueError("expected an unsigned 64-bit integer token")
    return token


class Index:
    """One serial stream. Call close() or use a context manager."""

    def __init__(self, horizon, *, library):
        if type(horizon) is not int or not 16 <= horizon < 1 << 32:
            raise ValueError("horizon must be an integer from 16 through 2**32 - 1")
        self._lib = library if isinstance(library, Library) else Library(library)
        self._out = (ct.c_uint64 * 12)()
        self._ptr = self._lib.create(horizon)
        if not self._ptr:
            raise MemoryError("native index allocation failed")
        self._free = weakref.finalize(self, self._lib.destroy, self._ptr)

    @property
    def _handle(self):
        if not self._free.alive:
            raise RuntimeError("index is closed")
        return self._ptr

    @property
    def position(self):
        return self._lib.position(self._handle)

    @property
    def storage_bytes(self):
        return self._lib.storage(self._handle)

    def append(self, token):
        if self._lib.append(self._handle, _word(token)):
            raise RuntimeError("native append failed")

    def extend(self, tokens):
        """Append observed IDs in bounded batches. Prior batches survive an invalid ID."""
        stream = map(_word, tokens)
        while batch := array("Q", islice(stream, 4096)):
            n = len(batch)
            view = (ct.c_uint64 * n).from_buffer(batch)
            if self._lib.extend(self._handle, view, n):
                raise RuntimeError("native prefill failed")

    def lookup(self):
        count = self._lib.lookup(self._handle, self._out)
        if not 0 <= count <= 4:
            raise RuntimeError("native lookup failed")
        return tuple(tuple(self._out[i : i + 3]) for i in range(0, 3 * count, 3))

    def close(self):
        self._free()

    def __enter__(self):
        if not self._free.alive:
            raise RuntimeError("index is closed")
        return self

    def __exit__(self, *exc):
        self.close()
