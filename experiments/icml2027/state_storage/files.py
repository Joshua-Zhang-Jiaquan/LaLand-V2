"""One sealed parent copy and one fresh, private output directory. Linux only."""

from contextlib import contextmanager
from hashlib import file_digest
import json
import mmap
import os
from pathlib import Path
import stat

import torch

from state_measure import digest, _same
from state_trace import _parse
from vocab_qualify.protocol import check

_TEMP = ".writing"
_SAVED = "credit"
_NAME = "first.pt"
_LIMIT = 1 << 20
_FLAGS = os.O_NOFOLLOW | os.O_CLOEXEC


def _identity(st):
    check(st.st_uid == os.geteuid(), "private owner required")
    return st.st_dev, st.st_ino


def _folder(path, *, writable=False):
    check(path == path.resolve(strict=True), "canonical physical directory required")
    st = path.stat()
    check(
        stat.S_ISDIR(st.st_mode)
        and stat.S_IMODE(st.st_mode) in ((0o700,) if writable else (0o500, 0o700)),
        "private scratch or parent directory required",
    )
    return _identity(st)


@contextmanager
def _open_dir(path, identity, names, *, writable=False):
    check(_folder(path, writable=writable) == identity, "directory changed")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | _FLAGS)
    try:
        check(
            _identity(os.fstat(fd)) == identity and set(os.listdir(fd)) == names,
            "unexpected directory contents or identity",
        )
        yield fd
        check(_folder(path, writable=writable) == identity, "directory replaced")
    finally:
        os.close(fd)


def _stamp(st):
    check(
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and stat.S_IMODE(st.st_mode) in (0o400, 0o600),
        "expected private single-link file",
    )
    return _identity(st), st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _at(fd, name):
    return _stamp(os.stat(name, dir_fd=fd, follow_symlinks=False))


@contextmanager
def _file(fd, name, *, create=False):
    stamp = None if create else _at(fd, name)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY if create else os.O_RDONLY | os.O_NONBLOCK
    with os.fdopen(
        os.open(name, flags | _FLAGS, 0o600, dir_fd=fd), "wb" if create else "rb"
    ) as stream:
        initial = _stamp(os.fstat(stream.fileno()))
        check(create or initial == stamp, "file changed before open")
        yield stream
        if create:
            stream.flush()
            os.fsync(stream.fileno())
        final = _stamp(os.fstat(stream.fileno()))
        check(final == _at(fd, name) and (create or final == stamp), "file changed during I/O")


def _json(meta, sha):
    # The native sidecar uses data.save with sorted keys and no trailing newline.
    return json.dumps(dict(meta, sha256=sha), sort_keys=True, indent=2, allow_nan=False).encode()


def _names(name):
    return name, Path(name).with_suffix(".json").name


class Files:
    def __init__(self, parent, scratch):
        source, name = parent.parent, parent.name
        check(
            not source.is_relative_to(scratch) and not scratch.is_relative_to(source),
            "overlapping storage",
        )
        self.source, self.name, self.scratch = source, name, scratch
        self.base = _folder(source)
        self.out = _folder(scratch, writable=True)
        check(self.base != self.out, "scratch aliases parent")
        with _open_dir(source, self.base, set(_names(name))) as fd:
            self.original = [_at(fd, p) for p in _names(name)]
        self.empty()

    def empty(self):
        with _open_dir(self.scratch, self.out, set(), writable=True):
            pass

    def publish(self, payload):
        """No overwrite or recovery. A failed write invalidates this private directory."""
        with _open_dir(self.scratch, self.out, set(), writable=True) as root:
            os.mkdir(_TEMP, 0o700, dir_fd=root)
            path = self.scratch / _TEMP
            uid = _folder(path, writable=True)
            binary, side = _names(_NAME)
            with _open_dir(path, uid, set(), writable=True) as fd:
                with _file(fd, binary, create=True) as stream:
                    torch.save(payload, stream)
                with _file(fd, binary) as stream:
                    actual = file_digest(stream, "sha256").hexdigest()
                with _file(fd, side, create=True) as stream:
                    stream.write(_json(payload["meta"], actual))
                os.fsync(fd)
                check(set(os.listdir(fd)) == {binary, side}, "unexpected staging files")
            check(set(os.listdir(root)) == {_TEMP}, "scratch changed during publication")
            os.rename(_TEMP, _SAVED, src_dir_fd=root, dst_dir_fd=root)
            os.fsync(root)
            check(_folder(self.scratch / _SAVED) == uid, "lost staged snapshot")
        return actual

    @contextmanager
    def read(self, role, sha, metadata):
        if role == "parent":
            self.empty()
            path, identity, name = self.source, self.base, self.name
        else:
            check(role == "snapshot", "wrong checkpoint role")
            with _open_dir(self.scratch, self.out, {_SAVED}, writable=True):
                path = self.scratch / _SAVED
                identity, name = _folder(path), _NAME
        binary, side = _names(name)
        with _open_dir(path, identity, {binary, side}) as fd:
            before = [_at(fd, p) for p in (binary, side)]
            check(role != "parent" or before == self.original, "parent replaced")
            with _file(fd, side) as stream:
                raw = stream.read(_LIMIT + 1)
                check(len(raw) <= _LIMIT, "oversized receipt")
                meta = _parse(raw)
                check(
                    meta.pop("sha256") == sha
                    and digest(meta) == metadata
                    and raw == _json(meta, sha),
                    "unwitnessed sidecar",
                )
            with _file(fd, binary) as stream:
                actual = file_digest(stream, "sha256").hexdigest()
                check(actual == sha, "wrong payload digest")
                # Reopen precisely the verified inode for torch's private CPU mapping.
                check(
                    torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE,
                    "private checkpoint mapping required",
                )
                payload = torch.load(
                    f"/proc/self/fd/{stream.fileno()}",
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
                check(
                    type(payload) is dict
                    and set(payload) == {"model", "optimizer", "meta"}
                    and payload["meta"] == meta
                    and _same(payload["meta"], meta),
                    "invalid payload structure or metadata",
                )
                yield actual, payload
            check(
                before == [_at(fd, p) for p in (binary, side)]
                and set(os.listdir(fd)) == {binary, side},
                "changed checkpoint pair",
            )
