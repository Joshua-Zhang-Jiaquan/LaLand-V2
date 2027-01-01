"""Offline release controls and one synthetic sequence of nine invoices."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from generated_device.tests.test_verify_result import pin
from graph_device import allocation as graph
from graph_device.tests import test_device as previous
from reuse_device import allocation as components
from combined_device import allocation, bundle, entry


def review(rate=False):
    first = previous.review(rate)
    return dict(first, version="combined-rate-d2-v1" if rate else "combined-d2-v1",
                prior=first["prior"] if rate else dict(entry.UNIT))


def invoices():
    raw, args = previous.paid()
    for key, name, seconds in [(graph.SLOT, "five", 458), (graph.SPEED, "six", 1908),
                               (components.SLOT, "seven", 140)]:
        raw["states"][key] = dict(id=name, status="job_succeeded", hours=round(seconds*8/3600, 5))
    return raw, dict(args, integrated="five", throughput="six", reuse="seven")


class TestAdmission(TestCase):
    def test_capacity_and_exact_charges(self):
        raw, args = invoices()
        states = raw["states"]
        self.assertEqual(allocation.scope(raw, **args)["with_proposal"], 40)
        for k in [graph.original.SLOT, graph.strict.SLOT, graph.strict.SPEED,
                  graph.units.SLOT, graph.SLOT, graph.SPEED, components.SLOT]:
            for bad in (dict(id="other"), dict(hours=0.27), dict(status="job_running")):
                altered = deepcopy(raw)
                altered["states"][k].update(bad)
                with self.assertRaises(ValueError):
                    allocation.scope(altered, **args)
        states[allocation.SLOT] = dict(id="eight", status="job_queuing", hours=4.)
        raw.update(committed=48, research_committed=40)
        self.assertEqual(allocation.scope(raw, **args, diagnostic="eight")["original"], 8)
        with self.assertRaises(ValueError):
            allocation.scope(raw, **args)
        second = dict(args, numerical="eight", numerical_ms=900000)
        with self.assertRaises(ValueError):
            allocation.scope(raw, **second)
        raw.update(committed=40, research_committed=32)
        states[allocation.SLOT].update(status="job_succeeded", hours=2.)
        self.assertEqual(allocation.scope(raw, **second)["with_proposal"], 40)
        for t in (True, 1800001, 900008):
            with self.assertRaises(ValueError):
                allocation.scope(raw, **dict(second, numerical_ms=t))
        states[allocation.SPEED] = dict(id="nine", status="job_running", hours=16.)
        raw.update(committed=48, research_committed=40, research_running=40)
        self.assertEqual(allocation.scope(raw, **second, diagnostic="nine")["running"], 40)
        with self.assertRaises(ValueError):
            allocation.scope(raw, **second)
        with self.assertRaises(ValueError):
            allocation.scope(raw, **args, diagnostic="eight")

    def test_protocol_pins(self):
        self.assertEqual(entry.raw(Path(entry.__file__).with_name("DESIGN.md")), entry.DESIGN)
        for rate in (False, True):
            row = entry.spec(rate)
            self.assertEqual(row["audit_targets"], not rate)
            self.assertEqual(row["minutes"], 120 if rate else 30)
            self.assertEqual(row["per_rank"], dict(rows=2, initial=64, reused=64, backward=64,
                                                   projections=224, first=2, continuations=62,
                                                   replays=62))
            self.assertFalse(row["training"] or row["approved"] or row["credit_hours"])
            self.assertEqual((row["priority"], row["world"], row["seed"]), (4, 8, 42))
            self.assertEqual((row["teacher"], row["decoder"]), ("captured", "refresh"))
            x = review(rate)
            entry.check_review(x, rate)
            for bad in (dict(x, prior=review(not rate)["prior"]), dict(x, before=8),
                        previous.review(rate), dict(x, closed={}), dict(x, qr7=64)):
                with self.assertRaises(ValueError):
                    entry.check_review(bad, rate)
        with self.assertRaises(ValueError):
            entry.spec(0)

    def test_two_component_decisions(self):
        base = dict(teacher="captured", decoder="refresh", integration_candidate=True)
        for changed in (base, dict(base, decoder="graph"), dict(base, teacher="native"),
                        dict(base, integration_candidate=False)):
            row = dict(decision=changed)
            digest = sha256(entry.canonical(row) + b"\n").hexdigest()
            with patch.object(entry, "SUMMARY", digest):
                if changed == base:
                    bundle.selected(row)
                else:
                    with self.assertRaises(ValueError):
                        bundle.selected(row)
            with self.assertRaises(ValueError):
                bundle.selected(row)

    def test_history_requires_exactness(self):
        values = {k: dict(exact=True, passed=True) for k in "abcde"}
        summary = dict(exact=True, passed=True, comparisons=values)
        bundle.passing(summary)
        for k in values:
            bad = deepcopy(summary)
            bad["comparisons"][k]["exact"] = False
            with self.assertRaises(ValueError):
                bundle.passing(bad)
        old = dict(initial={}, steps=[], torch="fixed", settings={},
                   updates={a+b: dict(state=pin(b)) for a in ("c", "n") for b in ("1", "2", "r")})
        bundle.ready(summary, old, old)
        for k in old["updates"]:
            changed = deepcopy(old)
            changed["updates"][k]["state"] = pin("different")
            with self.assertRaises(ValueError):
                bundle.ready(summary, changed, old)

    def test_occupancy_and_holds(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            pilot = root/"pilot"
            (root/"hl-next16").mkdir()
            (root/"hl-next16/hold").touch()
            entry.live(pilot)
            for rate in (True, False):
                base = entry.root_for(pilot, rate)
                work = base/"ledger"/base.name/"001"
                self.assertIs(entry.choice(work, pilot), rate)
                with self.assertRaises(ValueError):
                    entry.choice(work.parent/"002", pilot)
                work.mkdir(parents=True)
                for place in (base, work.parent, work):
                    (place/"pause").symlink_to("absent")
                    with self.assertRaises(ValueError):
                        entry.live(pilot)
                    (place/"pause").unlink()
