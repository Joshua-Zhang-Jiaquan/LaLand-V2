"""Generated inventory and proof controls. No hardware or scheduler."""
import ast
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from combined_device import allocation as previous
from combined_device.tests.test_admission import invoices
from generated_device.tests.test_verify_result import pin
from graph_device.tests.test_device import review as base_review
from stable_device.tests.test_evidence import example

from clock_device import allocation as jobs, bundle, entry as e


def configure(case):
    unit = {k: pin("history " + k) for k in ("ticket", "report", "receipt", "closure")}
    case.enterContext(patch.multiple(e, UNIT=unit, PRIOR_TIMING=unit["report"],
                                    COMBINED_MS=300000, COMBINED_RATE_MS=2250000))


def review(rate):
    supplied = base_review(rate)
    return dict(supplied, version="clock-rate-d2-v1" if rate else "clock-d2-v1",
                prior=supplied["prior"] if rate else dict(e.UNIT))


def ledger():
    raw, args = invoices()
    for slot, label, ms in ((previous.SLOT, "eight", e.COMBINED_MS),
                            (previous.SPEED, "nine", e.COMBINED_RATE_MS)):
        raw["states"][slot] = dict(id=label, status="job_succeeded", hours=round(ms*8/3600000, 5))
    return raw, dict(args, combined="eight", combined_rate="nine")


class Admission(TestCase):
    def setUp(self):
        configure(self)

    def test_incomplete_or_contradictory_pins(self):
        raw, args = ledger()
        bad = [dict(UNIT=dict(e.UNIT, **{k: None})) for k in e.UNIT]
        bad += [dict(UNIT=dict(e.UNIT, receipt=e.UNIT["closure"])),
                dict(PRIOR_TIMING=pin("other")), dict(PRIOR_STRICT=None),
                dict(COMBINED_MS=None), dict(COMBINED_MS=True), dict(COMBINED_MS=1800001),
                dict(COMBINED_RATE_MS=None), dict(COMBINED_RATE_MS=0),
                dict(COMBINED_RATE_MS=7200001)]
        for change in bad:
            with patch.multiple(e, **change):
                for check in (e.spec, lambda: e.check_review(review(True), True),
                              lambda: jobs.scope(raw, **args)):
                    with self.assertRaises(ValueError):
                        check()

    def test_geometry_and_launch_contract(self):
        root = Path(e.__file__).resolve().parents[1]
        self.assertEqual(e.raw(root/"clock_device/DESIGN.md"), e.DESIGN)
        self.assertEqual(e.raw(root/"clock_updates/cpu.json"), e.MIRROR)
        self.assertEqual(len(set(e.MODULES)), len(e.MODULES))
        self.assertTrue(all((root/name).is_file() for name in e.MODULES))
        self.assertEqual(jobs.materialize.__globals__["ENTRY"], jobs.ENTRY)
        for rate in (False, True):
            spec = e.spec(rate)
            self.assertEqual(spec["id"], e.TIMED if rate else e.RID)
            self.assertEqual([spec[k] for k in ("minutes", "priority", "world", "width", "seed")],
                             [120 if rate else 30, 4, 8, 131072, 42])
            self.assertEqual(spec["per_rank"], e.combined.spec(rate)["per_rank"])
            self.assertEqual(spec["clock_per_rank"], dict(
                forward=128, replay=128, gaussians=128, clock_builds=4, seed_builds=2))
            self.assertEqual(spec["prior_ms"], [300000, 2250000])
            self.assertFalse(spec["approved"] or spec["credit_hours"] or spec["training"])
            self.assertIs(spec["audit_targets"], not rate)
            self.assertEqual((spec["teacher"], spec["decoder"]), ("captured", "refresh"))
            good = review(rate)
            e.check_review(good, rate)
            for bad in (review(not rate), dict(good, prior=review(not rate)["prior"]),
                        dict(good, prior=dict(good["prior"], report=e.PRIOR_STRICT)),
                        dict(good, closed={}), dict(good, qr7=64), dict(good, before=8)):
                with self.assertRaises(ValueError):
                    e.check_review(bad, rate)
        source = ast.parse((root/"clock_device/rank.py").read_text())
        imports = {n.names[0].name for n in ast.walk(source) if isinstance(n, ast.ImportFrom)
                   and n.module == "clock_updates"}
        self.assertEqual(imports, {"run", "witnessed"})
        self.assertIn('"clock_device.rank"', Path(e.__file__).read_text())

    def test_prior_terminal_invoices(self):
        raw, args = ledger()
        self.assertEqual(jobs.scope(raw, **args)["with_proposal"], 40)
        for slot in (previous.SLOT, previous.SPEED):
            for bad in (dict(hours=0), dict(hours=True), dict(hours=2.7),
                        dict(id="wrong"), dict(status="job_failed")):
                broken = deepcopy(raw)
                broken["states"][slot].update(bad)
                with self.assertRaises(ValueError):
                    jobs.scope(broken, **args)
            broken = deepcopy(raw)
            broken["states"][slot[:-1]+"2"] = dict(broken["states"][slot], id="second")
            with self.assertRaises(ValueError):
                jobs.scope(broken, **args)
            del broken["states"][slot]
            with self.assertRaises(ValueError):
                jobs.scope(broken, **args)
        with self.assertRaises(ValueError):
            jobs.scope(raw, **dict(args, combined_rate="eight"))
        with self.assertRaises(ValueError):
            jobs.scope(raw, **dict(args, reuse="wrong"))

    def test_two_stages(self):
        raw, args = ledger()
        states = raw["states"]
        states[jobs.SLOT] = dict(id="ten", status="job_queuing", hours=4.)
        raw.update(committed=48, research_committed=40)
        self.assertEqual(jobs.scope(raw, **args, diagnostic="ten")["original"], 8)
        stage = dict(args, numerical="ten", numerical_ms=900000)
        for values in (args, stage):
            with self.assertRaises(ValueError):
                jobs.scope(raw, **values)
        raw.update(committed=40, research_committed=32)
        states[jobs.SLOT].update(status="job_succeeded", hours=2.)
        self.assertEqual(jobs.scope(raw, **stage)["with_proposal"], 40)
        for ms in (None, True, 900008, 1800001):
            with self.assertRaises(ValueError):
                jobs.scope(raw, **dict(stage, numerical_ms=ms))
        states[jobs.SPEED] = dict(id="eleven", status="job_running", hours=16.)
        raw.update(committed=48, research_committed=40, research_running=40)
        self.assertEqual(jobs.scope(raw, diagnostic="eleven", **stage)["running"], 40)
        for values in (stage, dict(args, diagnostic="ten")):
            with self.assertRaises(ValueError):
                jobs.scope(raw, **values)

    def test_pause_and_hold(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp).resolve()
            pilot = root/"pilot"
            (root/"hl-next16").mkdir()
            with self.assertRaises(ValueError):
                e.live(pilot)
            (root/"hl-next16/hold").touch()
            e.live(pilot)
            for rate in (False, True):
                trial = e.root_for(pilot, rate)
                attempt = trial/"ledger"/trial.name/"001"
                self.assertIs(e.choice(attempt, pilot), rate)
                with self.assertRaises(ValueError):
                    e.choice(attempt.parent/"002", pilot)
                attempt.mkdir(parents=True)
                for place in (trial, attempt.parent, attempt):
                    (place/"pause").symlink_to("absent")
                    with self.assertRaises(ValueError):
                        e.live(pilot)
                    (place/"pause").unlink()


class History(TestCase):
    def test_exact_arithmetic(self):
        _, original = example()
        candidate = deepcopy(original)
        bundle.ready(candidate, candidate, original)
        for name in original["updates"]:
            with patch.dict(candidate["updates"][name], state={}), self.assertRaises(ValueError):
                bundle.ready(candidate, candidate, original)
        for name in original["comparisons"]:
            with patch.dict(candidate["comparisons"][name], exact=False), self.assertRaises(ValueError):
                bundle.ready(candidate, candidate, original)
        for field in ("initial", "settings", "steps", "allocation", "torch"):
            with patch.dict(candidate, {field: None}), self.assertRaises(ValueError):
                bundle.ready(candidate, candidate, original)
        with patch.dict(candidate["stability"], settings={}), self.assertRaises(ValueError):
            bundle.ready(candidate, candidate, original)

    def test_complete_trajectory(self):
        original, _ = example()
        observed = deepcopy(original)
        observed["updates"][10]["seconds"] += .5
        status = dict(usable_for_feasibility=True, cap_passed=True, matches_arithmetic=True,
                      synthetic=True, approved=False, credit_hours=0)
        bundle.matched(status, observed, original)
        for k in status:
            with self.assertRaises(ValueError):
                bundle.matched(dict(status, **{k: not status[k]}), observed, original)
        for n, field in ((1, "state"), (2, "state"), (120, "state"), (60, "data"),
                         (3, "metrics"), (120, "metrics"), (7, "count"), (42, "step")):
            with patch.dict(observed["updates"][n-1], {field: None}), self.assertRaises(ValueError):
                bundle.matched(status, observed, original)
        for key in ("initial", "settings", "allocation", "torch", "stability"):
            with patch.dict(observed, {key: {}}), self.assertRaises(ValueError):
                bundle.matched(status, observed, original)
        observed["updates"].pop()
        with self.assertRaises(ValueError):
            bundle.matched(status, observed, original)
