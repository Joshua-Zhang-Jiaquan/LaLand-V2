"""Observe capacity and test one local replace, mapping and advisory lock.

Use two existing, disjoint owner-controlled directories. Only the candidate
receives a temporary directory. The checks say nothing about remote clients,
quota guarantees, crash survival or hardware eligibility.
"""

from contextlib import ExitStack
import errno
import fcntl
import hashlib
import json
import os
import secrets
import stat
import subprocess
import sys
import time


_DIR = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_SIZE = 256 * 1024
_STAGE = "staged"
_FINAL = "published"

# A new interpreter inherits the scratch directory descriptor only. Reopening
# the file creates an independent open file description for each flock.
_READER = """
import errno, fcntl, hashlib, mmap, os, stat, sys
directory, name, size, digest = sys.argv[1:]
fd = os.open(name, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=int(directory))
s = os.fstat(fd)
if (not stat.S_ISREG(s.st_mode) or stat.S_IMODE(s.st_mode) != 0o600
        or s.st_uid != os.geteuid() or s.st_nlink != 1 or s.st_size != int(size)):
    sys.exit(2)
with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as view:
    if hashlib.sha256(view).hexdigest() != digest:
        sys.exit(3)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError as error:
    sys.exit(20 if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK) else 4)
fcntl.flock(fd, fcntl.LOCK_UN)
sys.exit(21)
"""


def _require(ok):
    if not ok:
        raise ValueError


def _key(info):
    return info.st_dev, info.st_ino


def _open(stack, name, flags, parent=None):
    fd = os.open(name, flags, 0o600, dir_fd=parent)
    stack.callback(os.close, fd)
    return fd


def _directory(stack, raw):
    path = os.fspath(raw)
    _require(isinstance(path, str) and path.startswith("/") and path != "/")
    parts = path.split("/")[1:]
    _require(all(part not in ("", ".", "..") for part in parts))
    # Walk each component independently. O_PATH permits search-only ancestors.
    ancestor = _DIR | getattr(os, "O_PATH", os.O_RDONLY)
    fd = _open(stack, "/", ancestor)
    chain = set()
    for i, part in enumerate(parts):
        flags = ancestor if i + 1 < len(parts) else _DIR | os.O_RDONLY
        fd = _open(stack, part, flags, fd)
        info = os.fstat(fd)
        chain.add(_key(info))
    _require(info.st_uid == os.geteuid())
    return fd, _key(info), chain


def _space(fd):
    fs = os.fstatvfs(fd)
    unit = fs.f_frsize or fs.f_bsize
    _require(unit > 0 and 0 <= fs.f_bavail <= fs.f_blocks)
    return {"total_bytes": fs.f_blocks * unit, "available_bytes": fs.f_bavail * unit}


def _entry(fd, name):
    return _key(os.stat(name, dir_fd=fd, follow_symlinks=False))


def _remove(fd, name, known):
    # Never recursively delete a directory or follow a replaced entry.
    try:
        found = _entry(fd, name)
    except FileNotFoundError:
        return
    _require(found in known)
    os.unlink(name, dir_fd=fd)


def _finish(parent, name, ident, checks):
    _require(_entry(parent, name) == ident)
    os.rmdir(name, dir_fd=parent)
    checks["cleanup"] = True


def _reader(folder, digest, *, locked):
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", _READER, str(folder), _FINAL, str(_SIZE), digest],
        pass_fds=(folder,),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=20,
        check=False,
    )
    _require(result.returncode == (20 if locked else 21))


def _exercise(parent, checks):
    name = ".storage-probe-" + secrets.token_hex(16)
    with ExitStack() as stack:
        os.mkdir(name, mode=0o700, dir_fd=parent)
        try:
            ident = _entry(parent, name)
        except BaseException:
            os.rmdir(name, dir_fd=parent)
            raise
        stack.callback(_finish, parent, name, ident, checks)
        folder = _open(stack, name, _DIR | os.O_RDONLY, parent)
        meta = os.fstat(folder)
        _require(_key(meta) == ident and meta.st_uid == os.geteuid())
        os.fchmod(folder, 0o700)  # Clear inherited setgid on this newly created directory.
        _require(stat.S_IMODE(os.fstat(folder).st_mode) == 0o700)
        known = set()
        for leaf in (_FINAL, _STAGE):
            stack.callback(_remove, folder, leaf, known)

        def create(leaf):
            flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_RDWR | os.O_CLOEXEC
            fd = _open(stack, leaf, flags, folder)
            try:
                info = os.fstat(fd)
            except BaseException:
                os.unlink(leaf, dir_fd=folder)
                raise
            known.add(_key(info))
            _require(
                stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
            )
            os.fchmod(fd, 0o600)
            _require(stat.S_IMODE(os.fstat(fd).st_mode) == 0o600)
            return fd

        # Replace only our own empty target. Keep both files open for identity checks.
        target, stage = create(_FINAL), create(_STAGE)
        data = bytes(range(256)) * (_SIZE // 256)
        digest = hashlib.sha256(data).hexdigest()
        rest = memoryview(data)
        while rest:
            n = os.write(stage, rest)
            _require(n > 0)
            rest = rest[n:]
        os.fsync(stage)
        checks["file_fsync"] = True
        _require(_entry(folder, _FINAL) == _key(os.fstat(target)))
        _require(_entry(folder, _STAGE) == _key(os.fstat(stage)))
        os.replace(_STAGE, _FINAL, src_dir_fd=folder, dst_dir_fd=folder)
        _require(_entry(folder, _FINAL) == _key(os.fstat(stage)) and os.fstat(target).st_size == 0)
        checks["same_directory_replace"] = True
        os.fsync(folder)
        checks["directory_fsync"] = True
        fcntl.flock(stage, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _reader(folder, digest, locked=True)
        checks["mmap_checksum"] = checks["flock_exclusion"] = True
        fcntl.flock(stage, fcntl.LOCK_UN)
        _reader(folder, digest, locked=False)
        checks["flock_acquisition"] = True


def probe(private, candidate):
    result = dict(
        utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        ok=False,
        scope="same_host",
        capacity_reserved=False,
        hardware_qualified=False,
        payload_bytes=_SIZE,
        checks={},
    )
    phase = "directories"
    try:
        with ExitStack() as stack:
            source, a, parents_a = _directory(stack, private)
            destination, b, parents_b = _directory(stack, candidate)
            _require(a not in parents_b and b not in parents_a)
            phase = "capacity"
            result.update(
                private=_space(source), candidate=_space(destination), same_device=a[0] == b[0]
            )
            phase = "candidate_probe"
            _exercise(destination, result["checks"])
        result["ok"] = True
    except (Exception, KeyboardInterrupt) as error:
        result["failed_at"] = phase
        if isinstance(error, subprocess.TimeoutExpired):
            result["error"] = "timeout"
        elif isinstance(error, OSError):
            result["error"] = errno.errorcode.get(error.errno, "io")
        elif isinstance(error, KeyboardInterrupt):
            result["error"] = "interrupted"
        else:
            result["error"] = "invalid_or_failed_check"
    return result


def main(argv):
    # Never echo supplied arguments, exceptions, process output or paths.
    if len(argv) != 4 or set(argv[::2]) != {"--private", "--candidate"}:
        result = {"ok": False, "failed_at": "arguments"}
    else:
        result = probe(**{k[2:]: v for k, v in zip(argv[::2], argv[1::2])})
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
