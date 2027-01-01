"""Bounded reads of generated-device/f32le/v1 witnesses without importing the worker."""

from contextlib import contextmanager
from hashlib import sha256
from hmac import compare_digest
import math
import os
from pathlib import Path
import stat
from struct import pack, unpack

MAGIC = b"generated-device/f32le/v1\0"
INVENTORY = {"sha256", "elements", "tensors"}
RESULT = INVENTORY | {"reference", "exact", "passed", "max_abs", "max_fraction"}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _pin(pin):
    check(
        type(pin) is str and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
        "invalid digest",
    )
    return pin


def pins(expected, observed):
    check(type(observed) is dict and observed.keys() in (INVENTORY, RESULT), "missing inventory")
    _pin(observed["sha256"])
    n, size = observed["tensors"], observed["elements"]
    check(
        type(n) is int and type(size) is int and 0 < n <= 4096 and n <= size <= 2**31,
        "invalid inventory size",
    )
    if type(expected) is dict:
        check(
            expected.keys() == INVENTORY
            and all(
                type(expected[k]) is int and expected[k] == observed[k]
                for k in ("tensors", "elements")
            ),
            "reference inventory mismatch",
        )
        expected = expected["sha256"]
    expected = _pin(expected)
    if observed.keys() == RESULT:
        check(compare_digest(_pin(observed["reference"]), expected), "different original reference")
    return expected


@contextmanager
def _private(path):
    # Mirror generated_device.compare._parent and compare without a torch import.
    path = Path(path).absolute()
    check(path.name and ".." not in path.parts, "invalid witness path")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    directory = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        info = os.fstat(directory)
        check(
            info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
            "expected a private 0700 scratch directory",
        )
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            info = os.fstat(fd)
            check(
                stat.S_ISREG(info.st_mode)
                and info.st_uid == os.geteuid()
                and info.st_nlink == 1
                and stat.S_IMODE(info.st_mode) in (0o400, 0o600),
                "expected a private regular witness",
            )
            with os.fdopen(fd, "rb", closefd=False) as stream:
                yield stream
        finally:
            os.close(fd)
    finally:
        os.close(directory)


class Reader:
    """Hash exactly the bytes compared, including when the producer reuses a buffer."""

    def __init__(self, source):
        self.read = getattr(source, "read", None)
        if self.read is None:
            if isinstance(source, (bytes, bytearray, memoryview)):
                source = (source,)
            self.parts = iter(source)
        self.pending = memoryview(b"")
        self.digest = sha256()

    def _refill(self, size):
        if self.pending:
            return True
        if self.read is None:
            try:
                data = next(self.parts)
            except StopIteration:
                return False
        else:
            data = self.read(size)
        try:
            view = memoryview(data).cast("B")
        except (TypeError, ValueError):
            raise ValueError("expected contiguous binary witness chunks") from None
        if self.read is not None:
            check(len(view) <= size, "oversized binary read")
            if not view:
                return False
        check(view, "empty witness chunk")
        self.pending = view
        return True

    def take(self, size):
        out = bytearray(size)
        at = 0
        while at < size:
            check(self._refill(size - at), "truncated witness")
            part = self.pending[: size - at]
            out[at : at + len(part)] = part
            at += len(part)
            self.pending = (
                self.pending[len(part) :] if len(part) < len(self.pending) else memoryview(b"")
            )
            del part
        self.digest.update(out)
        return out

    def finish(self, pin):
        check(not self._refill(1), "trailing witness data")
        check(compare_digest(self.digest.hexdigest(), pin), "witness digest mismatch")


@contextmanager
def reader(source):
    if isinstance(source, (str, os.PathLike)):
        with _private(source) as stream:
            yield Reader(stream)
    else:
        yield Reader(source)


def frames(left, right, observed, category):
    """Yield validated labels and sizes. Consume exactly that many FP32 pairs before advancing."""

    def same(n):
        value = left.take(n)
        check(value == right.take(n), "different witness format, order, labels or shapes")
        return value

    tensors = observed["tensors"]
    header = MAGIC + pack("<Q", tensors)
    check(same(len(header)) == header, "wrong witness header")
    seen = set()
    remaining = observed["elements"]
    if category == "moments":
        check(tensors % 3 == 0, "incomplete AdamW inventory")
    for j in range(tensors):
        length, ndim = unpack("<QQ", same(16))
        check(0 < length <= 1024 and ndim <= 64, "invalid label size or dimensionality")
        try:
            name = same(length).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("invalid UTF-8 tensor label") from None
        check(name not in seen, "repeated tensor name")
        seen.add(name)
        shape = unpack(f"<{ndim}Q", same(8 * ndim))
        size = math.prod(shape)
        check(0 < size <= remaining - (tensors - j - 1), "invalid tensor size")
        remaining -= size
        kind, sep, key = name.partition("/")
        if category == "moments":
            check(kind == ("exp_avg", "exp_avg_sq", "step")[j % 3] and key, "invalid AdamW order")
            if j % 3 == 0:
                first = key, shape
            else:
                check(
                    key == first[0] and shape == (first[1] if j % 3 == 1 else ()),
                    "invalid AdamW triplet",
                )
        elif category == "weights":
            check(kind in ("parameter", "buffer") and key, "invalid weights label")
        else:
            check(not sep, "invalid generated gradient label")
        yield name, size
    check(remaining == 0, "missing tensor elements")
