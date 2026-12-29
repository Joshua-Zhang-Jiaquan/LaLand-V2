from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from transfer_storage import probe as p


@contextmanager
def override(owner, name, fn):
    """Keep fault injection local and avoid loading any nonessential modules."""
    previous = getattr(owner, name)
    setattr(owner, name, fn)
    try:
        yield
    finally:
        setattr(owner, name, previous)


def failing(error):
    def fail(*args, **kwargs):
        raise error
    return fail


class TestStorage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.private = self.root / "sensitive-control"
        self.candidate = self.root / "sensitive-candidate"
        for folder in (self.private, self.candidate):
            folder.mkdir(mode=0o700)
            for name in (p._STAGE, p._FINAL):
                (folder / name).write_bytes(b"untouched")

    def check_clean(self):
        for folder in (self.private, self.candidate):
            self.assertEqual(
                {f.name: f.read_bytes() for f in folder.iterdir()},
                {p._STAGE: b"untouched", p._FINAL: b"untouched"},
            )

    def invoke(self, *args):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "transfer_storage.probe", *args],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            timeout=45,
        )
        self.assertEqual(result.stderr, b"")
        self.assertEqual(len(result.stdout.splitlines()), 1)
        self.assertLess(len(result.stdout), 1024)
        self.assertNotIn(b"sensitive", result.stdout)
        self.assertNotIn(os.fsencode(self.root), result.stdout)
        self.check_clean()
        return result.returncode, json.loads(result.stdout)

    def test_success_and_anonymous_cli(self):
        code, data = self.invoke("--private", self.private, "--candidate", self.candidate)
        self.assertEqual(code, 0)
        self.assertTrue(data["ok"] and data["same_device"])
        self.assertFalse(data["capacity_reserved"] or data["hardware_qualified"])
        self.assertRegex(data["utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertTrue(0 < data["payload_bytes"] <= 1 << 20)
        self.assertEqual(
            data["checks"],
            dict(file_fsync=True, same_directory_replace=True, directory_fsync=True,
                 mmap_checksum=True, flock_exclusion=True, flock_acquisition=True, cleanup=True),
        )
        for key in ("private", "candidate"):
            space = data[key]
            self.assertEqual(set(space), {"total_bytes", "available_bytes"})
            self.assertTrue(0 <= space["available_bytes"] <= space["total_bytes"])
        for args in (
            ("--private", self.private, "--candidate", self.root / "sensitive-missing"),
            ("--private", self.private, "--private", self.private),
            ("--sensitive-invalid", self.root),
        ):
            code, data = self.invoke(*args)
            self.assertEqual(code, 1)
            self.assertFalse(data["ok"])

    def test_modes_and_synthetic_target(self):
        replace = os.replace
        info = []

        def inspect(src, dst, *, src_dir_fd, dst_dir_fd):
            self.assertEqual(src_dir_fd, dst_dir_fd)
            directory = os.fstat(src_dir_fd)
            stage = os.stat(src, dir_fd=src_dir_fd)
            target = os.stat(dst, dir_fd=dst_dir_fd)
            info.append((stat.S_IMODE(directory.st_mode), stat.S_IMODE(stage.st_mode),
                         stat.S_IMODE(target.st_mode), stage.st_size, target.st_size))
            replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        with override(os, "replace", inspect):
            data = p.probe(self.private, self.candidate)
        self.assertTrue(data["ok"])
        self.assertEqual(info, [(0o700, 0o600, 0o600, p._SIZE, 0)])
        self.check_clean()

    def test_reject_aliases_and_wrong_ownership_before_write(self):
        link = self.root / "link"
        link.symlink_to(self.candidate, target_is_directory=True)
        ancestor = self.root / "alias"
        ancestor.symlink_to(self.root, target_is_directory=True)
        for other in (
            link, ancestor / self.candidate.name, self.private, self.root,
            self.candidate / p._FINAL, self.root / "absent", "relative",
            str(self.candidate) + "/", str(self.root) + "/./" + self.candidate.name,
            str(self.private) + "/../" + self.candidate.name,
        ):
            for a, b in ((self.private, other), (other, self.private)):
                calls = []
                with override(os, "mkdir", lambda *a, **k: calls.append(True)):
                    self.assertEqual(p.probe(a, b)["failed_at"], "directories")
                self.assertEqual(calls, [])
        wrong = os.geteuid() + 1
        with override(os, "geteuid", lambda: wrong):
            self.assertEqual(p.probe(self.private, self.candidate)["failed_at"], "directories")
        self.check_clean()

    def failure(self, cleanup=True):
        report = p.probe(self.private, self.candidate)
        self.assertFalse(report["ok"])
        self.assertNotIn("sensitive", json.dumps(report))
        if cleanup:
            self.assertTrue(report["checks"]["cleanup"])
        self.check_clean()
        return report

    def test_no_permission_and_no_reuse(self):
        denied = PermissionError(errno.EACCES, "sensitive credentials")
        with override(os, "mkdir", failing(denied)):
            self.assertEqual(self.failure(False)["error"], "EACCES")
        collision = self.candidate / ".storage-probe-already"
        collision.mkdir()
        with override(p.secrets, "token_hex", lambda n: "already"):
            self.assertFalse(p.probe(self.private, self.candidate)["ok"])
        self.assertTrue(collision.is_dir())
        collision.rmdir()
        self.check_clean()

    def test_cleanup_after_io_errors(self):
        fault = OSError(errno.EIO, "sensitive filesystem details")
        for op in ("write", "replace", "fsync", "fchmod"):
            with override(os, op, failing(fault)):
                self.assertEqual(self.failure()["error"], "EIO")
        def fail_on_directory(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise fault

        with override(os, "fsync", fail_on_directory):
            self.assertTrue(self.failure()["checks"]["same_directory_replace"])
        with override(subprocess, "run", failing(subprocess.TimeoutExpired("sensitive", 1))):
            self.assertEqual(self.failure()["error"], "timeout")

    def test_fresh_process_detects_corruption_and_lock_failure(self):
        reader = p._reader

        def corrupt(folder, digest, *, locked):
            fd = os.open(p._FINAL, os.O_WRONLY, dir_fd=folder)
            try:
                os.pwrite(fd, b"!", 0)
            finally:
                os.close(fd)
            reader(folder, digest, locked=locked)

        with override(p, "_reader", corrupt):
            self.assertNotIn("mmap_checksum", self.failure()["checks"])
        with override(p.fcntl, "flock", lambda fd, operation: None):
            self.assertNotIn("flock_exclusion", self.failure()["checks"])
        flock = p.fcntl.flock

        def no_unlock(fd, operation):
            if operation != p.fcntl.LOCK_UN:
                flock(fd, operation)

        with override(p.fcntl, "flock", no_unlock):
            flags = self.failure()["checks"]
            self.assertTrue(flags["flock_exclusion"])
            self.assertNotIn("flock_acquisition", flags)
