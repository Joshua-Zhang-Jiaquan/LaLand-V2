"""Generated continuations test isolation, conditional serving and the evidence checks."""

from copy import deepcopy
from math import fsum, log
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from backoff_state import EMPTY
from calibrated_cache import Distribution
from confirmation_training.binding import bind
from passage_read.tests.test_replay import episode
from passage_trust import header, previous, observe, report, run, verify
from passage_trust.evidence import verify as check_prefix
from passage_trust.mix import State
from vote_state.observe import trajectory


class Executed(TestCase):
    def test_same_forecast_with_identical_openings(self):
        for start, cut in ((16128, 12288), (524032, 258048)):
            args = episode(start, cut)
            opening, _, words, native, rows, groups, _ = args
            view = (opening, rows, groups, trajectory(*args)["losses"])
            x = observe.replay(np.arange(144, dtype=np.int32) % 64, start,
                               words, native, view, view)
            for k in ("donor", "rotate", "exchange"):
                self.assertEqual(x["losses"][k], x["losses"]["guard"])
            for z in x["checks"].values():
                self.assertLess(z["maximum"], 1e-10)
            self.assertEqual(x["index_bytes"], 248070 * 10 + 2 * cut)
            self.assertAlmostEqual(fsum(p["gain"] for p in x["parts"].values()),
                                   fsum(view[3]["safe"]) - x["losses"]["guard"] * 256)

    def test_no_lookup_after_stop(self):
        ids = np.arange(400, dtype=np.uint32)
        opening = np.tile(np.r_[np.arange(128), np.full(128, 450)], 48).astype(np.uint32)
        # Keep every key visible. No target can receive passage mass.
        ids %= 128
        rows = ((),) * 256
        base = np.full(256, log(512.))
        view = (opening, rows, (EMPTY,) * 256, dict(keep=base, safe=base))
        called = []
        original = observe._checked

        def tracked(index, oracle, x, q, **kwargs):
            called.append(q.copy())
            return original(index, oracle, x, q, **kwargs)

        with patch.object(observe, "_checked", tracked):
            out = observe.replay(ids[:144], 16128, ids[144:], base, view, view)
        # The own read, rotated and partner calls stop together. Controls
        # always perform one separate intact call until position 256.
        self.assertEqual(len(called), 41 * 4 + 215)
        self.assertEqual(out["work"]["guard"]["reads"], 41)
        for k, n in (("guard", 41), ("prefix", 41), ("plain", 41), ("all", 256)):
            self.assertEqual(out["work"][k]["blocks"], n * 4)
        for i in range(256):
            q = called[min(i, 41) * 3 + i]
            np.testing.assert_array_equal(q, ids[i:i + 128])
        self.assertLess((out["losses"]["guard"] - log(512.)) * 256, log(2.))
        self.assertAlmostEqual(out["losses"]["guard"], out["losses"]["prefix"])
        self.assertAlmostEqual(out["losses"]["plain"], out["losses"]["guard"])

    def test_empty_index_and_altered_control(self):
        opening = np.full(12288, 818, dtype=np.int32)
        native = np.full(256, log(1024.))
        prefix = np.zeros(144, dtype=np.uint32)
        words = np.ones(256, dtype=np.uint32)
        view = (opening, ((),) * 256, (EMPTY,) * 256, dict(keep=native, safe=native))
        result = observe.replay(prefix, 16128, words, native, view, view)
        self.assertEqual(result["work"]["guard"]["hits"], 0)
        self.assertEqual(result["work"]["guard"]["reads"], 256)
        self.assertEqual(result["losses"]["guard"], log(1024.))
        changed = deepcopy(view)
        changed[-1]["safe"][0] -= .1
        with self.assertRaises(ValueError):
            observe.replay(prefix, 16128, words, native, changed, view)

    def test_ratio_verification_rejects_invalid_streams(self):
        records = []
        base = Distribution(.75, ((1, .25),))
        current = State("guard")
        for i in range(256):
            y = 1 + i % 3
            native = log(16.)
            allow = current.allow
            atoms = ((1, .5), (2, .5)) if allow else ()
            forecast = current.predict(base, atoms)
            loss, current = forecast.observe(y, native)
            records.append((allow, bool(atoms), .75, .25 if y == 1 else 0.,
                            dict(atoms).get(y, 0.), native, base.loss(y, native),
                            forecast.rate, loss))
        self.assertLess(check_prefix("guard", records)["maximum"], 1.e-10)
        for field in range(9):
            wrong = [list(z) for z in records]
            wrong[7][field] = not wrong[7][field] if field < 2 else wrong[7][field] + .1
            with self.assertRaises(ValueError):
                check_prefix("guard", wrong)

    def test_wrapped_callbacks_preserve_globals(self):
        ancestor = run.earlier
        old = ancestor.replay
        a, b = (run._capture(f, observe.replay) for f in (ancestor.ordinary, ancestor.packed))
        self.assertIs(a.__globals__["replay"], observe.replay)
        self.assertIs(b.__globals__["replay"], observe.replay)
        self.assertIsNot(old, observe.replay)
        self.assertIs(ancestor.replay, old)
        self.assertTrue(bind(ancestor.run, ordinary=a, packed=b, estimate=report.summarize))
        with self.assertRaises(ValueError):
            run._capture(ancestor.run, observe.replay)

    def test_work_and_source_accounting(self):
        # Synthetic reduction with the prior public means as unchanged controls.
        h = header("packed")
        earlier = previous("packed")
        self.assertEqual(h["pairs"], 20)
        n = h["targets"]
        levels = earlier["comparison"]["levels"]
        rows, observations = [], []
        for i in range(40):
            domain = h["domains"][i // 20]
            baseline = levels["safe"]["by_domain"][domain]
            row = {k: baseline for k in report.LEVELS}
            for k in ("read", "flat", "safe", "native", "recent"):
                row[k] = levels[k]["by_domain"][domain]
            rows.append(row)
            work = {}
            for k in observe.ARMS:
                num = 256 if k in ("prior", "all") else 41
                work[k] = dict(reads=num, hits=num, votes=4*num, blocks=4*num, atoms=20*num)
            observations.append(dict(
                work=work, index_bytes=earlier["evidence"]["work"]["index_bytes"],
                mass=0., peak_mass=0., parts={"present": dict(count=256, reads=41, gain=0.),
                                           "absent": dict(count=0, reads=0, gain=0.)},
                checks={k: dict(maximum=0., peak=0.) for k in observe.ARMS},
            ))
        e = run.aggregate(observations, h)
        for k in ("prior", "all"):
            e["work"][k]["atoms"] = earlier["evidence"]["work"]["atoms"]
        c = report.summarize("packed", rows)
        for k in ("read", "flat", "safe", "native", "recent"):
            c["levels"][k] = levels[k]
        result = dict(source=h, comparison=c, evidence=e)
        self.assertIn("Ineligible", verify.render(result))
        self.assertTrue(e["efficient"])
        self.assertEqual(e["work"]["guard"]["reads"], 41 * n // 256)
        for path, val in ((("work", "prefix", "reads"), 23), (("work", "guard", "votes"), 0),
                          (("checks", "plain", "peak"), log(4.)), (("mean_mass",), .126),
                          (("parts", "absent", "count"), 10), (("efficient",), False)):
            modified = deepcopy(result)
            node = modified["evidence"]
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = val
            with self.assertRaises(ValueError):
                verify.validate(modified)
