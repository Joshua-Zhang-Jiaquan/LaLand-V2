"""Ordered FP32 witnesses for disposable local audits. Run outside measured updates.

The pin covers the complete little-endian stream, including tensor boundaries.
Use an exclusive private scratch directory and immutable input tensors throughout
each call. Only the caller can authenticate the reference pin independently.
"""

from contextlib import contextmanager
from hashlib import sha256
from hmac import compare_digest
import os
from pathlib import Path
import stat
from struct import pack

import numpy as np
import torch

__all__ = ["fingerprint", "save", "compare"]
_MAGIC = b"generated-device/f32le/v1\x00"
_CHUNK = 1 << 19  # 2 MiB of FP32 per transfer


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _parts(items):
    """Yield framing and value bytes. Never use file contents as a size or tensor shape."""
    _require(isinstance(items, dict) and items, "empty or invalid tensor inventory")
    yield False, _MAGIC + pack("<Q", len(items))
    for name, x in items.items():
        _require(type(name) is str and name, "invalid tensor label")
        _require(
            type(x) in (torch.Tensor, torch.nn.Parameter)
            and x.layout == torch.strided
            and x.device.type in ("cpu", "cuda")
            and x.dtype == torch.float32
            and not x.is_nested
            and not x.is_neg()
            and not x.is_conj()
            and x.is_contiguous()
            and x.numel() > 0,
            "expected a nonempty contiguous FP32 tensor",
        )
        label = name.encode("utf-8")
        yield False, pack("<QQ", len(label), x.ndim) + label + pack(f"<{x.ndim}Q", *x.shape)
        # Both views are metadata only. Slice before the synchronous CPU transfer.
        flat = x.detach().view(-1)
        for i in range(0, flat.numel(), _CHUNK):
            host = flat[i : i + _CHUNK].cpu().numpy().astype("<f4", copy=False)
            _require(np.isfinite(host).all(), "nonfinite input")
            yield True, memoryview(host).cast("B")


def _errors(reference, data):
    """Use two bounded FP64 scratch arrays, including for extreme finite FP32 inputs."""
    before = np.frombuffer(reference, dtype="<f4")
    _require(np.isfinite(before).all(), "nonfinite reference")
    delta = np.subtract(np.frombuffer(data, dtype="<f4"), before, dtype=np.float64)
    np.abs(delta, out=delta)
    limit = np.abs(before, dtype=np.float64)
    limit *= 0.002
    limit += 1e-5
    absolute = float(delta.max())
    passed = bool((delta <= limit).all())
    delta /= limit
    return absolute, float(delta.max()), passed


def _scan(items, *, writer=None, reader=None, expected=None):
    now, previous = sha256(), sha256()
    absolute = fraction = 0.0
    passed = True
    elements = 0
    for values, data in _parts(items):
        now.update(data)
        if values:
            elements += len(data) // 4
        if writer is not None:
            if writer.write(data) != len(data):
                raise OSError("short witness write")
        if reader is not None:
            old = reader.read(len(data))
            _require(len(old) == len(data), "truncated witness")
            previous.update(old)
            if values:
                a, f, within = _errors(old, data)
                absolute = max(absolute, a)
                fraction = max(fraction, f)
                passed = passed and within
            else:
                _require(old == data, "different tensor order, labels, shapes or format")
    result = dict(sha256=now.hexdigest(), elements=elements, tensors=len(items))
    if reader is not None:
        _require(reader.read(1) == b"", "trailing witness data")
        _require(compare_digest(previous.hexdigest(), expected), "reference digest mismatch")
        result.update(
            reference=expected,
            exact=compare_digest(result["sha256"], expected),
            max_abs=absolute,
            max_fraction=fraction,
            passed=passed,
        )
    return result


@contextmanager
def _parent(path):
    path = Path(path).absolute()
    _require(path.name and ".." not in path.parts, "invalid witness path")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    directory = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        info = os.fstat(directory)
        _require(
            info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700,
            "expected a private 0700 scratch directory",
        )
        yield directory, path.name
    finally:
        os.close(directory)


def fingerprint(items):
    """Hash an insertion-ordered inventory without storing a reference."""
    return _scan(items)


def save(path, items):
    """Exclusively create a private witness. Remove this call's partial file on failure."""
    with _parent(path) as (directory, name):
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=directory)
        try:
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb", closefd=False) as stream:
                    result = _scan(items, writer=stream)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.fsync(directory)
            return result
        except BaseException:
            os.unlink(name, dir_fd=directory)
            raise


def compare(path, items, *, expected):
    """Verify a pinned witness and report signed-byte equality and numerical agreement.

    Pass the trusted reference's lowercase SHA256 hex string as expected.
    Each value must satisfy abs(current - reference) <= 1e-5 + 0.002 * abs(reference).
    """
    _require(
        type(expected) is str
        and len(expected) == 64
        and all(c in "0123456789abcdef" for c in expected),
        "invalid reference digest",
    )
    with _parent(path) as (directory, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            info = os.fstat(fd)
            _require(
                stat.S_ISREG(info.st_mode)
                and info.st_uid == os.geteuid()
                and info.st_nlink == 1
                and stat.S_IMODE(info.st_mode) in (0o400, 0o600),
                "expected a private regular witness",
            )
            with os.fdopen(fd, "rb", closefd=False) as stream:
                return _scan(items, reader=stream, expected=expected)
        finally:
            os.close(fd)
