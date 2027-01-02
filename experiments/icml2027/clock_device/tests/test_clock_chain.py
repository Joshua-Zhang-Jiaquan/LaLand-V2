"""Two generated release pairs, including real event hashing and summary replay."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from combined_device import bundle as parent, entry as old
from generated_device import bundle as original
from generated_device.tests.test_verify_result import pin
from graph_device.tests.test_device import review as sample
from stable_device import checks
from stable_device.tests.test_evidence import example
from sustained_protocol import bundle as timed
from sustained_protocol.tests.test_chain import put

from clock_device import bundle, entry as e


class Chain(TestCase):
    def setUp(self):
        here = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(here.cleanup)
        self.root = Path(here.name).resolve()
        self.rate, self.proof = example()
        self.start = 10**18 - 10

    def folder(self, name):
        p = self.root / name / "ledger" / name / "001"
        p.mkdir(parents=True, exist_ok=True, mode=0o700)
        return p

    def record(self, api, speed, prior):
        name = api.TIMED if speed else api.RID
        folder = self.folder(name)
        label = "combined" if api is old else "clock"
        commit, release = pin(label+"-commit"), pin(label+"-release")
        trial = put(folder, "spec", api.spec(speed))
        review = dict(sample(speed), trial=trial, release=release, prior=prior,
                      version=label + ("-rate-d2-v1" if speed else "-d2-v1"))
        manifest = dict(commit=commit, release=release, spec=trial, phase="diagnose", created=1,
                        before=0, inputs={}, name=name+"/001", review=put(folder, "review", review))
        ticket = put(folder, "manifest", manifest)
        put(folder, "entered", dict(manifest=ticket, started_ns=self.start))
        raw = deepcopy(self.rate if speed else self.proof)
        if api is e:  # Match all updates, allow the clocks to differ.
            for worker in raw["workers"]:
                worker["start_ns"] += 7
                worker["end_ns"] += 7
        report = put(folder, "report", raw)
        if speed:
            put(folder, "summary", checks.validate_timing(raw, self.proof))
            for name, row in zip(timed.EVENTS, raw["updates"], strict=True):
                put(folder, name, dict(manifest=ticket, event="update", **row))
        else:
            put(folder, "summary", checks.validate(raw))
            for i in range(6):
                put(folder, f"event-{i+1}", original.expected_event(raw, i, ticket))
        put(folder, "exit", dict(manifest=ticket, status=0, entered_ns=self.start,
                                 ended_ns=10**18 + (2001 if speed else 21)*10**9))
        (folder/"worker.log").touch(mode=0o600)
        hashes = {k: e.raw(folder/(k+".json")) for k in (timed.ORDER if speed else original.ORDER)}
        receipt = sha256(e.canonical(hashes)).hexdigest()
        return dict(ticket=ticket, report=report, receipt=receipt, closure=pin(ticket))

    def test_receipts(self):
        graph = put(self.folder(e.graph.RID), "report", self.proof)
        graph_rate = put(self.folder(e.graph.TIMED), "report", self.rate)
        self.enterContext(patch.object(e.combined, "PRIOR_STRICT", graph))
        self.enterContext(patch.dict(e.combined.component.PRIOR, report=graph_rate))
        self.enterContext(patch.object(old, "PRIOR_STRICT", graph))

        # Stub only the earlier component experiment. Replay all four generated
        # update and timing directories using the source workers' own verifiers.
        basis = parent.basis

        def earlier(folder, review, meta, *, rate=False):
            if rate:
                return basis(folder, review, meta, rate=True)
            self.assertEqual(folder, self.folder(old.component.RID))
            self.assertEqual(review["prior"], old.UNIT)

        self.enterContext(patch.object(parent, "basis", earlier))
        a = self.record(old, False, old.UNIT)
        b = self.record(old, True, a)
        self.enterContext(patch.multiple(
            e, PRIOR_STRICT=a["report"], PRIOR_TIMING=b["report"], UNIT=b,
            PREVIOUS=(pin("combined-commit"), pin("combined-release")),
            COMBINED_MS=22000, COMBINED_RATE_MS=2002000,
        ))
        c = self.record(e, False, b)
        d = self.record(e, True, c)
        numerical, rate = self.folder(e.RID), self.folder(e.TIMED)
        summary, receipt = bundle.replay(numerical, c["ticket"], c["receipt"])
        self.assertTrue(summary["exact"])
        self.assertEqual(receipt, c["receipt"])
        summary, receipt = bundle.replay_timing(rate, numerical, d["ticket"], d["receipt"])
        self.assertTrue(summary["usable_for_feasibility"])
        self.assertEqual(receipt, d["receipt"])

        metadata, _ = original._blob(rate/"manifest.json")
        review, _ = original._blob(rate/"review.json")
        for key in ("release", "commit", "spec"):
            with self.assertRaises(ValueError):
                bundle.basis(numerical, review, dict(metadata, **{key: pin("bad")}), rate=True)
        with self.assertRaises(ValueError):
            bundle.replay_timing(rate, self.folder(old.RID), d["ticket"], d["receipt"])
        with self.assertRaises(ValueError):
            bundle.replay(numerical, c["ticket"], pin("different"))
        with patch.object(e, "PREVIOUS", (pin("different"), e.PREVIOUS[1])), self.assertRaises(ValueError):
            bundle.replay(numerical, c["ticket"])
        for key in (old.RID, old.TIMED):
            with self.assertRaises(ValueError):
                bundle._elapsed(self.folder(key), a["ticket"] if key == old.RID else b["ticket"], 10)
        put(self.folder(old.TIMED), "event-119", dict(event="changed"))
        with self.assertRaisesRegex(ValueError, "receipt"):
            bundle.replay(numerical, c["ticket"], c["receipt"])
