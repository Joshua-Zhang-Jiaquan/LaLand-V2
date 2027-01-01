"""Two linked synthetic private releases. No hardware, training data or network."""

from pathlib import Path
import runpy
import unittest

from generated_device.tests import test_bundle as arithmetic
from generated_device.tests.test_verify_result import pin
from generated_device import bundle as prior_bundle
from sustained_protocol import entry, bundle, validate
from sustained_protocol.tests.test_report import fake


def put(folder, key, data):
    p = folder / (key + ".json")
    p.unlink(missing_ok=True)
    entry.record(p, data)
    return entry.raw(p)


class TestChain(unittest.TestCase):
    def setUp(self):
        self.raw, ref = fake()
        prior = arithmetic.Bundle()
        prior.setUp()
        self.addCleanup(prior.doCleanups)
        self.pilot = prior.d / "pilot"
        self.pilot.mkdir()
        hold = prior.d / "hl-next16" / "hold"
        hold.parent.mkdir()
        hold.touch()
        self.a = entry.arithmetic_for(self.pilot)
        self.a.mkdir(mode=0o700, parents=True)
        for p in list(prior.d.iterdir()):
            if p.is_file():
                p.rename(self.a / p.name)
        self.root = entry.root_for(self.pilot)
        self.target = self.root / "ledger" / entry.RID / "001"
        self.src = self.root / "release" / pin("commit")
        for d in (self.root, self.root / "ledger", self.target.parent, self.target,
                  self.src.parent, self.src):
            d.mkdir(mode=0o700)
        helper = Path(entry.__file__).resolve().parents[1] / "state_mount" / "verify.py"
        members = set(runpy.run_path(str(helper))["ENTRY"]) | set(entry.MODULES)
        lines = []
        for k in sorted(members):
            p = self.src / "experiments/icml2027" / k
            p.parent.mkdir(parents=True, exist_ok=True)
            if k == "state_mount/verify.py":
                p.write_bytes(helper.read_bytes())
            elif k == "sustained_protocol/rows.json":
                p.write_bytes(Path(entry.__file__).with_name("rows.json").read_bytes())
            else:
                p.write_bytes(b"# tiny fixture\n")
            lines.append(f"{entry.raw(p)}  {p.relative_to(self.src)}\n")
        index = self.src / "files.sha256"
        index.write_text("".join(lines))
        release = entry.raw(index)
        review, _ = prior_bundle._blob(self.a / "review.json")
        manifest, _ = prior_bundle._blob(self.a / "manifest.json")
        review["release"] = manifest["release"] = release
        manifest["review"] = put(self.a, "review", review)
        ticket = put(self.a, "manifest", manifest)
        for k in ("entered", "exit", *(f"event-{i}" for i in range(1, 7))):
            obj, _ = prior_bundle._blob(self.a / f"{k}.json")
            put(self.a, k, dict(obj, manifest=ticket))
        _, receipt = prior_bundle.replay(self.a, ticket)
        self.basis = dict(
            ticket=ticket, receipt=receipt, closure=pin("invoice"), report=entry.raw(self.a / "report.json")
        )
        trial = put(self.target, "spec", entry.spec())
        self.review = dict(review, version="sustained-d2-v1", trial=trial,
                           prior=self.basis, account=pin("after closure"))
        self.manifest = dict(manifest, spec=trial, name=entry.RID + "/001",
                             review=put(self.target, "review", self.review))
        self.ticket = put(self.target, "manifest", self.manifest)
        self.ref = ref

    def _preflight(self):
        return entry.preflight(self.target, self.pilot, self.ticket, self.src, initial=True)

    def _finish(self):
        put(self.target, "entered", dict(manifest=self.ticket, started_ns=10**18 - 100))
        for key, update in zip(bundle.EVENTS, self.raw["updates"], strict=True):
            put(self.target, key, dict(manifest=self.ticket, event="update", **update))
        put(self.target, "report", self.raw)
        put(self.target, "summary", validate(self.raw, self.ref))
        put(self.target, "exit", dict(manifest=self.ticket, entered_ns=10**18 - 100,
                                      ended_ns=10**18 + 2001 * 10**9, status=0))
        (self.target / "worker.log").touch(mode=0o600)

    def test_whole_capture(self):
        self.assertEqual(self._preflight(), self.manifest)
        self._finish()
        with self.assertRaises(ValueError):
            self._preflight()
        summary, receipt = bundle.replay(self.target, self.a, self.ticket)
        self.assertTrue(summary["usable_for_feasibility"])
        self.assertGreater(summary["launcher_seconds"], summary["max_worker_seconds"])
        self.assertEqual(bundle.replay(self.target, self.a, self.ticket, receipt), (summary, receipt))
        with self.assertRaises(ValueError):
            bundle.replay(self.target, self.a, self.ticket, pin("bad"))
        put(self.target, "event-085", dict(manifest=self.ticket, event="bad"))
        with self.assertRaisesRegex(ValueError, "observation"):
            bundle.replay(self.target, self.a, self.ticket)

    def test_expired_window(self):
        self._finish()
        put(self.target, "exit", dict(status=0, manifest=self.ticket, entered_ns=10**18 - 100,
                                     ended_ns=10**18 + 7200 * 10**9))
        with self.assertRaisesRegex(ValueError, "successful exit"):
            bundle.replay(self.target, self.a, self.ticket)

    def test_missing_or_changed_proof(self):
        for key in self.basis:
            invalid = dict(self.review, prior=dict(self.basis, **{key: pin("new")}))
            if key == "closure":
                # The billing seal is authenticated by the host, absent from worker mounts.
                invalid["prior"]["closure"] = ""
            with self.assertRaises(ValueError):
                bundle.basis(self.a, invalid, self.manifest)
        with self.assertRaises(ValueError):
            bundle.basis(self.a, self.review, dict(self.manifest, commit=pin("different")))
        with self.assertRaises(ValueError):
            entry.check_review(dict(self.review, version="generated-d2-v1"))
        with self.assertRaises(ValueError):
            entry.check_review(dict(self.review, prior={}))

    def test_pause_either_and_verify_source(self):
        for d in (self.target, self.a, self.root, self.root.parent, self.root.parent / "round-four"):
            d.mkdir(mode=0o700, exist_ok=True)
            stop = d / "pause"
            stop.symlink_to("absent")
            with self.assertRaises(ValueError):
                self._preflight()
            stop.unlink()
        self.assertEqual(self._preflight(), self.manifest)
        p = self.src / "experiments/icml2027/sustained_protocol/rows.json"
        p.write_text("[]")
        with self.assertRaises(ValueError):
            entry.preflight(self.target, self.pilot, self.ticket, self.src, initial=False)
        with self.assertRaises(ValueError):
            self._preflight()
