"""Offline admission, replay and failure checks. No network, GPU or real receipts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from generated_device import allocation as original
from generated_device.tests import test_allocation as inventory
from generated_device.tests.test_verify_result import pin
from stable_device import allocation as stable
from unit_device import allocation as units
from graph_device import allocation as jobs, bundle, entry


def review(timed):
    unique = {k: pin(k) for k in entry.UNIT}
    return dict(
        version="graph-rate-d2-v1" if timed else "graph-d2-v1",
        billing=pin("billing"), trial=pin("trial"), before=0, qr7=32,
        release=pin("new build"), account=pin("account"),
        closed={name: dict(checkpoint=pin(name+"w"), chain=pin(name+"c"), closure=pin(name+"x"))
                for name in entry.ARMS},
        prior=unique if timed else dict(entry.UNIT),
    )


def paid():
    case = inventory.PostTraining()
    case.setUp()
    for k, uid, t in ((original.SLOT, "one", 397), (stable.SLOT, "two", 541),
                      (stable.SPEED, "three", 3290), (units.SLOT, "four", 72)):
        case.rows[k] = dict(id=uid, status="job_succeeded", hours=round(t*8/3600, 5))
    args = dict(case.params, prior="one", recheck="two", timing="three",
                ticks=3290000, component="four")
    return case.raw, args


class Guards(TestCase):
    def test_spec(self):
        for rate in (False, True):
            proposal = entry.spec(rate)
            self.assertEqual(proposal["minutes"], 120 if rate else 30)
            self.assertEqual([proposal[k] for k in ("world", "priority", "width", "seed")],
                             [8, 4, 131072, 42])
            self.assertEqual(proposal["per_rank"], dict(rows=2, initial=64, reused=64, backward=64))
            self.assertFalse(proposal["training"] or proposal["approved"] or proposal["credit_hours"])
            x = review(rate)
            entry.check_review(x, rate)
            with self.assertRaises(ValueError):
                entry.check_review(x, not rate)
            for v in [dict(x, prior=review(not rate)["prior"]), dict(x, qr7=40),
                      dict(x, closed={}), dict(x, before=8), dict(x, release="")]:
                with self.assertRaises(ValueError):
                    entry.check_review(v, rate)
        with self.assertRaises(ValueError):
            entry.spec(0)

    def test_exact_predecessor(self):
        pre = review(False)
        meta = dict(release=pre["release"], commit=pin("new source"))
        old = dict(review=pin("prior review"), commit=entry.PREVIOUS[0], release=entry.PREVIOUS[1])
        obs = dict(closed=pre["closed"])
        prior = entry.UNIT
        records = [(old, prior["ticket"]), (obs, old["review"]), ({}, prior["report"])]
        for passed in (True, False):
            with patch.object(bundle.original, "_blob", side_effect=records), patch.object(
                bundle.units, "replay", return_value=({"decoder": {"green": passed}}, prior["receipt"])
            ):
                args = (Path("/example/ledger/id/001"), pre, meta)
                if passed:
                    self.assertEqual(bundle.basis(*args), {})
                else:
                    with self.assertRaises(ValueError):
                        bundle.basis(*args)

    def test_five_exact_and_historical(self):
        ids = ("a", "b", "c", "d", "e")
        summary = dict(passed=True, exact=True,
                       comparisons={k: dict(passed=True, exact=True) for k in ids})
        ref = dict(initial="start", steps=[1, 2], settings={}, torch="fixed", updates={
            prefix+n: dict(state=pin(n)) for n in ("1", "2", "r") for prefix in ("n", "c")})
        bundle.ready(summary, ref, ref)
        for k in ids:
            s = deepcopy(summary)
            s["comparisons"][k]["exact"] = False
            with self.assertRaises(ValueError):
                bundle.ready(s, ref, ref)
        for k in ref["updates"]:
            changed = deepcopy(ref)
            changed["updates"][k]["state"] = pin("unexpected")
            with self.assertRaises(ValueError):
                bundle.ready(summary, changed, ref)
        with self.assertRaises(ValueError):
            bundle.ready(summary, dict(ref, torch="different"), ref)

    def test_invoices_and_scopes(self):
        raw, args = paid()
        self.assertEqual(jobs.scope(raw, **args)["with_proposal"], 40)
        for key in (original.SLOT, stable.SLOT, stable.SPEED, units.SLOT):
            for edit in (dict(hours=9), dict(status="job_running"), dict(id="different")):
                copy = deepcopy(raw)
                copy["states"][key].update(edit)
                with self.assertRaises(ValueError):
                    jobs.scope(copy, **args)
        raw["states"][jobs.SLOT] = dict(id="five", status="job_succeeded", hours=1.)
        with self.assertRaises(ValueError):
            jobs.scope(raw, **args)
        full = dict(args, graph="five", graph_ms=450000)
        self.assertEqual(jobs.scope(raw, **full)["with_proposal"], 40)
        with self.assertRaises(ValueError):
            jobs.scope(raw, **dict(full, graph_ms=550000))
        raw["states"][jobs.SPEED] = dict(id="six", status="job_queuing", hours=16.)
        raw.update(research_committed=40, committed=48)
        self.assertEqual(jobs.scope(raw, **full, diagnostic="six")["original"], 8)
        with self.assertRaises(ValueError):
            jobs.scope(raw, **full)
        with self.assertRaises(ValueError):
            jobs.scope(raw, **args, diagnostic="five")

    def test_stops(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            pilot = base/"pilot"
            (base/"hl-next16").mkdir()
            (base/"hl-next16/hold").touch()
            entry.live(pilot)
            for root in (entry.units.root_for(pilot), entry.root_for(pilot), entry.root_for(pilot, True)):
                folder = root/"ledger"/root.name/"001"
                folder.mkdir(parents=True)
                for p in (root, folder.parent, folder):
                    (p/"pause").symlink_to("missing")
                    with self.assertRaises(ValueError):
                        entry.live(pilot)
                    (p/"pause").unlink()
            self.assertTrue(entry.choice(folder, pilot))
            with self.assertRaises(ValueError):
                entry.choice(folder.parent/"002", pilot)
