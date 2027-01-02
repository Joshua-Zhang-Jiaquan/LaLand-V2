"""Private append-only files with a caller-witnessed receipt after each durable append."""

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys

from endpoint_correction import need, valid

FILES = (
    ("bind.json",)
    + tuple(f"check-{i:02}.json" for i in range(16))
    + tuple(f"doc-{i:03}.json" for i in range(256))
)


def locations(private, *inputs):
    folder = Path(private)
    need(
        folder.is_absolute()
        and folder.resolve() == folder
        and folder.parent.is_dir()
        and not folder.is_symlink(),
        "expected an absolute, canonical private destination",
    )
    for path in inputs:
        p = Path(path)
        need(
            p.resolve(strict=True) == p
            and p.is_dir()
            and not folder.is_relative_to(p)
            and not p.is_relative_to(folder),
            "noncanonical input or overlapping private destination",
        )
    return folder


@contextmanager
def lease(folder, receipt, *, writing):
    fresh = writing and receipt is None
    if fresh:
        folder.mkdir(mode=0o700)
        parent = os.open(folder.parent, os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    else:
        need(valid(receipt), "resume or replay needs an external receipt")
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if fresh:
            # Clear a possible setgid bit inherited from the trusted private parent.
            os.fchmod(fd, 0o700)
            os.fsync(fd)
        info = os.fstat(fd)
        need(
            stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.getuid()
            and folder.resolve(strict=True) == folder,
            "unsafe private archive",
        )
        fcntl.flock(fd, (fcntl.LOCK_EX if writing else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()


def _extend(chain, name, raw):
    chain.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())


def _read(chain, path):
    info = path.lstat()
    need(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and stat.S_IMODE(info.st_mode) == 0o600
        and info.st_uid == os.getuid()
        and 0 < info.st_size < 65536,
        "unexpected file in private archive",
    )
    raw = path.read_bytes()
    obj = json.loads(raw)
    need(_encode(obj) == raw, "noncanonical receipt bytes")
    _extend(chain, path.name, raw)
    return obj


def prefix(folder, header, receipt, *, complete):
    names = tuple(sorted(p.name for p in folder.iterdir()))
    need(
        valid(receipt)
        and names
        and names == FILES[: len(names)]
        and (not complete or len(names) == len(FILES)),
        "unwitnessed, unexpected or incomplete archive",
    )
    chain = sha256()
    data = [_read(chain, folder / name) for name in names]
    need(
        chain.hexdigest() == receipt and _encode(data[0]) == _encode(header),
        "wrong reader, caller receipt or file contents",
    )
    return data[1:], chain


def append(folder, chain, index, obj, emit):
    path = folder / FILES[index]
    planned = chain.copy()
    _extend(planned, path.name, _encode(obj))
    # A supervisor can retain this commitment even if the writer dies after linking the file.
    print(index, "prepared receipt=" + planned.hexdigest(), file=sys.stderr, flush=True)
    emit(path, obj)
    _read(chain, path)
    need(chain.digest() == planned.digest(), "failed archive readback")
    print(index, "verified receipt=" + chain.hexdigest(), file=sys.stderr, flush=True)
