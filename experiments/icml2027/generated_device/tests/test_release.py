"""Build a fresh SHA256 test repository using the real inventory verifier."""

from pathlib import Path
import runpy
from subprocess import check_output
from tempfile import TemporaryDirectory
from unittest import TestCase

from generated_device.release import CHECK, ENTRY, materialize


class SourceRelease(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = self.base / "source"
        self.repo.mkdir()
        self.git("init", "-q", "--object-format=sha256")
        checker = Path(__file__).resolve().parents[4] / CHECK
        for name in runpy.run_path(str(checker))["ENTRY"]:
            p = self.repo / "experiments" / "icml2027" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"# synthetic worker member\n")
        check = self.repo / CHECK
        check.parent.mkdir(parents=True, exist_ok=True)
        check.write_bytes(checker.read_bytes())
        self.entry = self.repo / ENTRY
        self.entry.parent.mkdir(exist_ok=True, parents=True)
        self.entry.write_text("# committed\n")
        ignored = self.entry.parent / "tests"
        ignored.mkdir()
        (ignored / "test_ignored.py").write_bytes(b"ignored")
        self.snapshot()

    def git(self, *args):
        return check_output(
            [
                "git",
                "-C",
                str(self.repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgSign=false",
                *args,
            ],
            text=True,
        ).strip()

    def snapshot(self):
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        self.commit = self.git("rev-parse", "HEAD")
        self.tree = self.git("rev-parse", "HEAD^{tree}")

    def build(self, name, expected=None):
        path = self.base / name
        path.mkdir(mode=0o700, exist_ok=True)
        return materialize(self.repo, path, self.commit, self.tree, expected=expected)

    def test_object_only_reproducibility(self):
        self.entry.write_text("# uncommitted\n")
        result = self.build("first")
        self.assertEqual(self.build("second", result["release"]), result)
        entry = self.base / "first" / self.commit / ENTRY
        self.assertEqual(entry.read_text(), "# committed\n")
        self.assertFalse((entry.parent / "tests").exists())
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.build("first")

    def test_wrong_pin_or_symlink(self):
        with self.assertRaisesRegex(ValueError, "changed release inventory"):
            self.build("wrong", "0" * 64)
        self.assertFalse((self.base / "wrong" / self.commit).exists())
        self.entry.unlink()
        self.entry.symlink_to("linked")
        self.snapshot()
        with self.assertRaisesRegex(ValueError, "unexpected release member"):
            self.build("linked")

    def test_public_destination_and_wrong_tree(self):
        (self.base / "public").mkdir()
        (self.base / "public").chmod(0o755)
        with self.assertRaisesRegex(ValueError, "private"):
            self.build("public")
        self.tree = "a" * 64
        with self.assertRaisesRegex(ValueError, "tree mismatch"):
            self.build("moved")
