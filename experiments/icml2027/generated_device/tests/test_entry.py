"""Synthetic file trees and rank metadata. No training frameworks or devices."""

from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import runpy

from generated_device import entry, rank


def pin(name):
    return sha256(name.encode()).hexdigest()


class Exercise(TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        base = Path(td.name).resolve()
        self.pilot = base / "pilot"
        self.pilot.mkdir()
        self.hold = base / "hl-next16" / "hold"
        self.hold.parent.mkdir()
        self.hold.touch()
        root = entry.root_for(self.pilot)
        root.parent.mkdir()
        commit = pin("commit")
        self.work = root / "ledger" / entry.RID / "001"
        self.source = root / "release" / commit
        for d in (
            root,
            root / "ledger",
            self.work.parent,
            self.work,
            self.source.parent,
            self.source,
        ):
            d.mkdir(mode=0o700)
        icml = self.source / "experiments" / "icml2027"
        helper = Path(entry.__file__).resolve().parents[1] / "state_mount" / "verify.py"
        members = sorted(
            set(runpy.run_path(str(helper))["ENTRY"]) | set(entry.D2_MODULES)
        )
        lines = []
        for key in members:
            path = icml / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                helper.read_bytes() if key == "state_mount/verify.py" else b"# test\n"
            )
            lines.append(
                entry.raw(path) + "  " + str(path.relative_to(self.source)) + "\n"
            )
        index = self.source / "files.sha256"
        index.write_text("".join(lines))
        trial = self.work / "spec.json"
        entry.record(trial, entry.spec())
        self.review = dict(
            version="generated-d2-v1",
            billing=pin("billing"),
            trial=entry.raw(trial),
            release=entry.raw(index),
            account=pin("account"),
            qr7=32,
            before=0,
            closed={
                arm: {key: pin(arm + key) for key in ("checkpoint", "chain", "closure")}
                for arm in entry.ARMS
            },
        )
        entry.record(self.work / "review.json", self.review)
        self.manifest = dict(
            name=entry.RID + "/001",
            phase="diagnose",
            commit=commit,
            release=entry.raw(index),
            spec=entry.raw(trial),
            review=entry.raw(self.work / "review.json"),
            inputs={},
            created=1,
            before=0,
        )
        entry.record(self.work / "manifest.json", self.manifest)
        self.ticket = entry.raw(self.work / "manifest.json")

    def check(self, initial=True):
        return entry.preflight(
            self.work, self.pilot, self.ticket, self.source, initial=initial
        )

    def test_fresh_and_closed(self):
        self.assertEqual(self.check(), self.manifest)
        (self.work / "entered.json").touch()
        with self.assertRaisesRegex(ValueError, "already started"):
            self.check()
        self.assertEqual(self.check(False), self.manifest)

    def test_rehashed_indented_manifest_is_unreplayable(self):
        manifest = self.work / "manifest.json"
        manifest.write_text(json.dumps(self.manifest, indent=2) + "\n")
        self.ticket = entry.raw(manifest)
        for initial in (True, False):
            with self.assertRaisesRegex(ValueError, "noncanonical"):
                self.check(initial)

    def test_manifest_binds_files_and_hold(self):
        self.hold.unlink()
        with self.assertRaisesRegex(ValueError, "standalone hold"):
            self.check()
        self.hold.touch()
        (self.work / "review.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.check()

    def test_queued_and_active_mount_pauses(self):
        root = entry.root_for(self.pilot)
        for folder in (
            root.parent,
            root,
            root.parent / "round-four",
            self.work.parent,
            self.work,
        ):
            folder.mkdir(parents=True, exist_ok=True)
            for dangling in (False, True):
                with self.subTest(where=folder, dangling=dangling):
                    stop = folder / "pause"
                    if dangling:
                        stop.symlink_to("missing")
                    else:
                        stop.touch()
                    with self.assertRaisesRegex(ValueError, "pause"):
                        entry.live(self.pilot)
                    stop.unlink()
                    entry.live(self.pilot)

    def test_release_and_pause(self):
        stop = entry.root_for(self.pilot) / "pause"
        stop.symlink_to("absent")
        with self.assertRaisesRegex(ValueError, "pause"):
            self.check()
        stop.unlink()
        (self.source / "other.py").touch()
        with self.assertRaisesRegex(ValueError, "unlisted"):
            self.check()

    def test_require_all_four_closures(self):
        original = self.review["closed"]
        bad = dict(original, H2=original["H1"])
        for change in (
            dict(closed=bad),
            dict(before=8),
            dict(before=False),
            dict(qr7=40),
            dict(qr7=7),
            dict(billing=""),
            dict(approved=True),
        ):
            with self.assertRaises(ValueError):
                entry.check_review(dict(self.review, **change))

    def test_single_use_and_scope(self):
        p = self.work / "candidate.json"
        entry.record(p, entry.spec())
        self.assertEqual(p.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            entry.record(p, dict(unexpected=True))
        self.assertEqual(entry.raw(p), self.manifest["spec"])
        with patch.dict(
            os.environ,
            {
                "WORLD_SIZE": "32",
                "MASTER_PORT": "1",
                "PYTHONPATH": "other",
                "PET_NNODES": "17",
                "PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync",
                "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync",
                "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
                "RANK": "4",
            },
        ):
            env = entry.launch_environment(self.source)
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertNotIn("other", env["PYTHONPATH"])
            self.assertNotIn("PYTORCH_ALLOC_CONF", env)
            self.assertNotIn("PYTORCH_NO_CUDA_MEMORY_CACHING", env)
            self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
            self.assertFalse(
                {"MASTER_PORT", "RANK", "WORLD_SIZE", "PET_NNODES"}.intersection(env)
            )

    def test_identity(self):
        d = dict(
            WORLD_SIZE="8",
            LOCAL_WORLD_SIZE="8",
            GROUP_RANK="0",
            TORCHELASTIC_RESTART_COUNT="0",
            TORCHELASTIC_MAX_RESTARTS="0",
        )
        for i in range(8):
            ok = dict(d, RANK=str(i), LOCAL_RANK=str(i))
            self.assertEqual(rank.rank_identity(ok), i)
            for key in ok:
                with self.assertRaises(ValueError):
                    rank.rank_identity(dict(ok, **{key: "42"}))
        with self.assertRaises(ValueError):
            rank.rank_identity(dict(d, RANK="4", LOCAL_RANK="5"))

    def test_worker_materials(self):
        worker = self.source / "experiments/icml2027/generated_device/rank.py"
        worker.unlink()
        with self.assertRaisesRegex(ValueError, "missing D2 module"):
            self.check(False)

    def test_running(self):
        lock = self.work.parent / "worker.lock"
        with lock.open("xb") as handle:
            with self.assertRaisesRegex(ValueError, "missing attempt"):
                entry.running(self.work, self.ticket)
            entry.record(
                self.work / "entered.json", dict(manifest=self.ticket, started_ns=1)
            )
            with self.assertRaisesRegex(ValueError, "lock is free"):
                entry.running(self.work, self.ticket)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "bad launcher receipt"):
                entry.running(self.work, pin("wrong"))
            entry.running(self.work, self.ticket)
            (self.work / "exit.json").symlink_to("missing")
            with self.assertRaisesRegex(ValueError, "closed"):
                entry.running(self.work, self.ticket)

    def test_missing_result(self):
        for stem in ["report", "summary"] + [f"event-{i}" for i in range(1, 7)]:
            with self.assertRaisesRegex(ValueError, "missing generated"):
                entry.completed(self.work)
            entry.record(self.work / (stem + ".json"), {})
        entry.completed(self.work)
