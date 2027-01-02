"""Check the matched route and reject inconsistent evidence on generated input."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from region_trust import MODES, VIEWS, header, report, run, verify
from vote_state.run import trajectory


def observer():
    """Match the production global lookup in each of two nested views."""
    def visit():
        trajectory(range(258048), 524032)

    rows = []
    for i in range(40):
        visit()
        visit()
        rows.append(dict(scores={k: 1.0 + i * .01 for k in report.LEVELS}))
    return rows


def outcome():
    item = dict(positions=1, multiple=0, revisits=0, updates=1, votes=1, retained=.5)
    values = dict.fromkeys(("rate", "native", "sparse", "loss", "posterior", "pooled"), 0.)
    return dict(work={m: item.copy() for m in MODES}, region=1., stripe=1.001, errors=values)


class Authentication(TestCase):
    def test_source_and_order(self):
        for panel, expected in (("packed", 63), ("ordinary", 3)):
            self.assertEqual(header(panel)["groups"], expected)
        with patch.object(run.old, "packed", observer), patch.object(run.old, "summarize",
                return_value={}), patch.object(run.old, "reconcile", return_value={}), patch.object(
                run, "previous") as prior, patch.object(run, "replay", return_value=outcome()):
            with patch.object(run.old, "trajectory", return_value={}) as parent:
                with self.assertRaises(ValueError):
                    run.collect("packed")
                self.assertFalse(parent.called)
            # Preserve the frozen callback identity without running the archived estimator.
            original = trajectory
            with patch.dict(observer.__globals__, trajectory=lambda *args: {}):
                with patch.object(run.old, "trajectory", observer.__globals__["trajectory"]):
                    records, stats = run.collect("packed")
                    self.assertEqual(prior.call_count, 1)
                    self.assertEqual(len(records), 40)
                    self.assertTrue(all(set(r) == set(report.LEVELS) for r in records))
                    self.assertAlmostEqual(records[-1]["recent"], 1.39)
                    self.assertEqual(stats["intact"]["work"]["pool"]["updates"], 40)
            self.assertIs(run.old.trajectory, original)

    def test_verify_and_tamper(self):
        rows = [{k: 2. + i * j / 2000 for j, k in enumerate(report.LEVELS)} for i in range(40)]
        table = report.summarize("packed", rows)
        proof = {v: run._aggregate([outcome()] * 40) for v in VIEWS}
        receipt = dict(source=header("packed"), comparison=table, evidence=proof)
        gates = dict(exact=dict(eligible=40, votes=40, mean_retain=dict(pooled=.5)))
        prior = dict(levels=table["levels"], views={v: dict(gates=gates) for v in VIEWS})
        with patch.object(verify, "previous", return_value=prior):
            self.assertIn("Reading and update counts", verify.render(receipt))
            for key in ("votes", "updates", "positions", "multiple", "revisits", "mean_retain"):
                bad = deepcopy(receipt)
                bad["evidence"]["exchange"]["work"]["pool"][key] += 100
                with self.assertRaises(ValueError):
                    verify.validate(bad)
            bad = deepcopy(receipt)
            bad["source"]["groups"] = 3
            with self.assertRaises(ValueError):
                verify.validate(bad)
            bad = deepcopy(receipt)
            bad["evidence"]["intact"]["maximum"]["pooled"] = 1.e-7
            with self.assertRaises(ValueError):
                verify.validate(bad)
