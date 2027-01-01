"""Private, fixed-size, append-only receipts. No pickle or model dependency."""

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
from struct import Struct
from tempfile import mkstemp

STEP, END = 24, 480
ERRORS = ("permutation", "future", "no_memory")
RAW, POOLED = 4 * 2 * 16 * 16 * 4, 4 * 2 * 16 * 4
# Ordered page bytes and running Python float maxima, exactly as observed.
TRAILER = Struct("<8B3d")
SIZE = RAW + POOLED + TRAILER.size
MAGIC = b"frozen-transfer-24-v1\0"
HEADER = Struct("<H32s32s32s32s")
LENGTH = len(MAGIC) + HEADER.size + STEP * SIZE


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).digest()


def encode(raw, pooled, pages, errors):
    need(
        type(raw) is type(pooled) is bytes and len(raw) == RAW and len(pooled) == POOLED
        and len(pages) == 4 and all(len(row) == 2 for row in pages)
        and all(type(p) is int and 0 <= p < 79 for row in pages for p in row)
        and set(errors) == set(ERRORS) and all(type(x) is float for x in errors.values()),
        "wrong quartet dimensions",
    )
    return raw + pooled + TRAILER.pack(
        *(p for row in pages for p in row), *(errors[k] for k in ERRORS)
    )


def metadata(row):
    need(len(row) == SIZE, "truncated quartet")
    values = TRAILER.unpack_from(row, RAW + POOLED)
    return [list(values[i:i+2]) for i in range(0, 8, 2)], dict(zip(ERRORS, values[8:], strict=True))


def _checked(rows, maxima):
    for row in rows:
        pages, errors = metadata(row)
        need(all(a != b and max(a, b) < 79 for a, b in pages)
             and all(maxima[k] <= errors[k] <= 2e-5 for k in ERRORS)
             and all(map(isfinite, memoryview(row)[:RAW + POOLED].cast("f"))),
             "invalid page, control or feature")
        maxima = errors
    return maxima


def _sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _regular(path, *, staged=False):
    info = path.lstat()
    need(
        stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
        and (stat.S_IMODE(info.st_mode) == 0o400 or
             (staged and stat.S_IMODE(info.st_mode) == 0o600))
        and (info.st_size == LENGTH or (staged and info.st_size <= LENGTH)),
        "invalid private receipt",
    )


@contextmanager
def exclusive(root):
    """One writer or verifier, on an owned local filesystem with directory locks."""
    need(root.is_absolute() and root.parent.resolve(strict=True) == root.parent,
         "canonical progress path required")
    if not os.path.lexists(root):
        root.mkdir(mode=0o700)
        _sync(root.parent)
    fd = os.open(root, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        st = os.fstat(fd)
        need(st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o700,
             "private progress directory required")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _publish(dest, blob):
    """Commit without replacing any name and sync the containing directory."""
    fd, stage = mkstemp(dir=dest.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
            f.flush()
            os.fchmod(f.fileno(), 0o400)
            os.fsync(f.fileno())
        os.link(stage, dest, follow_symlinks=False)
    finally:
        os.unlink(stage)
    _sync(dest.parent)
    _regular(dest)
    need(dest.read_bytes() == blob, "receipt readback failed")


class Journal:
    def __init__(self, root, proof, panel):
        need(len(panel) == END, "wrong transfer population")
        code = Path(__file__).resolve().parent
        files = ["__init__.py", "__main__.py", "journal.py"]
        self.context = digest([proof, [sha256((code / name).read_bytes()).hexdigest()
                                       for name in files]])
        self.root = root
        self.orders = [
            digest([[view, item.q.digest(), item.pages, item.row_index]
                    for view, item in panel[i:i+STEP]])
            for i in range(0, END, STEP)
        ]

    def _path(self, end):
        return self.root / f"through-{end:03d}.bin"

    def _header(self, end, prev, body):
        return MAGIC + HEADER.pack(end, self.context, prev, self.orders[end // STEP - 1],
                                   sha256(body).digest())

    def load(self, expected):
        files = set()
        for path in self.root.iterdir():
            if re.fullmatch(r"\.pending-[a-z0-9_]{8}", path.name):
                _regular(path, staged=True)
                continue  # A killed writer may leave an uncommitted staging file.
            files.add(path)
        count = len(files) * STEP
        need(count <= END and files == {self._path(i) for i in range(STEP, count + 1, STEP)},
             "unexpected files or missing prefix")
        need((count == 0 and expected is None) or
             (count and type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected)),
             "supply the independent last receipt commitment")
        prev = bytes(32)
        rows = []
        for end in range(STEP, count + 1, STEP):
            path = self._path(end)
            _regular(path)
            blob = path.read_bytes()
            body = blob[-STEP * SIZE:]
            need(len(blob) == LENGTH and blob.startswith(self._header(end, prev, body)),
                 "broken receipt chain or changed capture")
            rows.extend(body[i:i+SIZE] for i in range(0, len(body), SIZE))
            prev = sha256(blob).digest()
        need(not count or prev.hex() == expected, "wrong last receipt commitment")
        self.maxima = _checked(rows, dict.fromkeys(ERRORS, 0.0))
        self.end, self.previous = count, prev
        return rows

    def append(self, rows):
        need(len(rows) == STEP and self.end < END and all(len(row) == SIZE for row in rows),
             "incomplete or extra shard")
        maxima = _checked(rows, self.maxima)
        body = b"".join(rows)
        end = self.end + STEP
        blob = self._header(end, self.previous, body) + body
        _publish(self._path(end), blob)
        self.end, self.previous, self.maxima = end, sha256(blob).digest(), maxima
        return self.previous.hex()
