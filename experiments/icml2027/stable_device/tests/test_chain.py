"""Three linked private mock releases, including an unsuccessful first comparison."""
from copy import deepcopy
from pathlib import Path
import runpy
from unittest import TestCase
from unittest.mock import patch

from generated_device import bundle as original
from generated_device.tests.test_verify_result import pin
from sustained_protocol.tests import test_chain as fixtures
from stable_device import bundle, checks, entry
from stable_device.tests.test_evidence import example


class Chain(TestCase):
    def setUp(self):
        t = fixtures.TestChain()
        t.setUp()
        self.addCleanup(t.doCleanups)
        self.pilot = t.pilot
        self.a = entry.prior_for(self.pilot)
        self.b = entry.prior_for(self.pilot, True)
        rate = entry.root_for(self.pilot, True)
        self.c = rate / "ledger" / entry.TIMED / "001"
        self.folder = {}
        self.ticket = {}
        self.review = {}
        self.meta = {}
        self.timing, self.first = example()
        self.t = t

        # Fabricate a scientific failure while keeping the original launcher exit intact.
        old = deepcopy(t.ref)
        old["updates"]["c1"]["metrics"]["background"] = 0.75
        bad = dict(passed=False, exact=False, max_abs=0.25, max_fraction=0.25 / 0.0015)
        old["comparisons"]["c1_vs_n1"].update(bad, scalars=bad.copy())
        old.update(exact=False, passed=False)
        ticket = t.basis["ticket"]
        self.emit(self.a, ticket, old, original.validate)
        result, receipt = original.replay(self.a, ticket)
        self.assertFalse(result["passed"])
        self.initial = dict(t.basis, receipt=receipt, report=entry.raw(self.a / "report.json"))
        self.override("FAILED", self.initial)
        man, _ = original._blob(self.a / "manifest.json")
        self.override("PREVIOUS", (man["commit"], man["release"]))
        self.install(False, self.initial)

    def override(self, name, value):
        p = patch.object(entry, name, value)
        p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def emit(folder, ticket, raw, verify):
        put = fixtures.put
        put(folder, "entered", dict(manifest=ticket, started_ns=10**18 - 2))
        for i in range(6):
            put(folder, "event-" + str(i + 1), original.expected_event(raw, i, ticket))
        put(folder, "report", raw)
        put(folder, "summary", verify(raw))
        put(folder, "exit", dict(manifest=ticket, entered_ns=10**18 - 2,
                                 ended_ns=10**18 + 21 * 10**9, status=0))
        (folder / "worker.log").touch(mode=0o600)

    def install(self, rate, prior):
        folder, version = ((self.c, "stable-rate-d2-v1") if rate else (self.b, "stable-d2-v1"))
        root = entry.root_for(self.pilot, rate)
        commit = pin("stable release")
        dest = root / "release" / commit
        self.folder[rate] = dest
        for p in (root, root / "ledger", folder.parent, folder, dest.parent, dest):
            p.mkdir(mode=0o700)
        helper = Path(entry.__file__).resolve().parents[1] / "state_mount" / "verify.py"
        members = set(runpy.run_path(str(helper))["ENTRY"]) | set(entry.MODULES)
        rows = []
        for k in sorted(members):
            p = dest / "experiments/icml2027" / k
            p.parent.mkdir(parents=True, exist_ok=True)
            if k in ("state_mount/verify.py", "sustained_protocol/rows.json"):
                p.write_bytes((helper.parents[1] / k).read_bytes())
            else:
                p.write_text("# mock source\n")
            rows.append(f"{entry.raw(p)}  {p.relative_to(dest)}\n")
        inventory = dest / "files.sha256"
        inventory.write_text("".join(rows))
        release = entry.raw(inventory)
        trial = fixtures.put(folder, "spec", entry.spec(rate))
        review = self.review[rate] = dict(self.t.review, version=version, trial=trial,
                                          prior=prior, release=release)
        manifest = self.meta[rate] = dict(self.t.manifest, name=root.name + "/001",
            commit=commit, release=release, spec=trial, review=fixtures.put(folder, "review", review))
        self.ticket[rate] = fixtures.put(folder, "manifest", manifest)

    def start(self, rate=False):
        folder = self.c if rate else self.b
        return entry.preflight(folder, self.pilot, self.ticket[rate], self.folder[rate], initial=True)

    def complete(self):
        self.assertEqual(self.start(), self.meta[False])
        self.emit(self.b, self.ticket[False], self.first, checks.validate)
        summary, witness = bundle.replay(self.b, self.ticket[False])
        self.assertEqual(bundle.replay(self.b, self.ticket[False], witness), (summary, witness))
        return dict(ticket=self.ticket[False], receipt=witness, closure=pin("new invoice"),
                    report=entry.raw(self.b / "report.json"))

    def test_three_step(self):
        self.install(True, self.complete())
        self.assertEqual(self.start(True), self.meta[True])
        t = self.t
        t.target, t.ticket, t.raw = self.c, self.ticket[True], self.timing
        # Use the same event chronology as the first throughput proposal.
        fixtures.put(self.c, "entered", dict(manifest=t.ticket, started_ns=10**18 - 100))
        for k, row in zip(bundle.timed.EVENTS, t.raw["updates"], strict=True):
            fixtures.put(self.c, k, dict(manifest=t.ticket, event="update", **row))
        fixtures.put(self.c, "report", t.raw)
        fixtures.put(self.c, "summary", checks.validate_timing(t.raw, self.first))
        fixtures.put(self.c, "exit", dict(manifest=t.ticket, entered_ns=10**18 - 100,
                                         ended_ns=10**18 + 2001 * 10**9, status=0))
        (self.c / "worker.log").touch(mode=0o600)
        result, digest = bundle.replay_timing(self.c, self.b, t.ticket)
        self.assertTrue(result["usable_for_feasibility"])
        self.assertEqual(bundle.replay_timing(self.c, self.b, t.ticket, digest), (result, digest))
        with self.assertRaises(ValueError):
            self.start(True)
        fixtures.put(self.a, "summary", {"unexpected": 1})
        with self.assertRaises(ValueError):
            bundle.replay_timing(self.c, self.b, t.ticket)

    def test_manifest_and_explicit_negative(self):
        with self.assertRaises(ValueError):
            entry.check_review(dict(self.review[False], prior=dict(self.initial, ticket=pin("wrong"))))
        receipt = self.complete()
        self.install(True, receipt)
        with self.assertRaises(ValueError):
            bundle.basis(self.b, self.review[True], dict(self.meta[True], commit=pin("x")), rate=True)
        with self.assertRaises(ValueError):
            entry.check_review(dict(self.review[True], prior=self.initial), rate=True)
        with self.assertRaises(ValueError):
            bundle.replay(self.b, self.ticket[False], pin("wrong"))

    def test_hold_and_source(self):
        for p in (self.b, self.a, entry.root_for(self.pilot), self.b.parents[3]):
            block = p / "pause"
            block.symlink_to("absent")
            with self.assertRaises(ValueError):
                self.start()
            block.unlink()
        self.assertEqual(self.start(), self.meta[False])
        row = self.folder[False] / "experiments/icml2027/stable_device/rank.py"
        row.write_text("# altered\n")
        with self.assertRaises(ValueError):
            self.start()
