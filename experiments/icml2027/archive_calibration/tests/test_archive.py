"""Short generated streams and synthetic participant scores only."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from archive_calibration import header, measure, stats, table
from short_reader_262.index import _rows


def fixture(prefix, cut, observed, donor=None):
    if donor is None:
        donor = np.arange(cut, dtype=np.uint32)+400
    streams = [_rows(np.r_[a, prefix[cut:], observed]) for a in (prefix[:cut], donor)]
    return measure._lists(prefix, donor, observed.tolist(), streams, cut)


def document():
    return (np.arange(128, dtype=np.uint32)+100,
            np.arange(256, dtype=np.uint32)+700)


class Views(unittest.TestCase):
    def test_cut_opens_gate(self):
        ids, y = document()
        ids[36:41] = [1, 2, 3, 4, 9]
        ids[60:64] = [2, 3, 4, 8]
        ids[-4:] = [1, 2, 3, 4]
        y[0] = 8
        native = np.full(256, 5.)
        views = fixture(ids, 40, y)
        self.assertEqual(views[0][0][0], ((40, 9, 4),))
        self.assertEqual(views[0][1][0], ((), (), ()))
        for rows, groups in views[1:]:
            self.assertEqual(rows[0], ())
            self.assertEqual(groups[0][2], ((63, 8),))
        out = [measure._episode(native, y.tolist(), *v, 128, 40) for v in views]
        rate = (1/32 + 1/2 + 15/16)/4
        self.assertAlmostEqual(out[0][0][0], native[0]-np.log1p(-rate))
        self.assertEqual(out[0][2]["crossing_votes"], 1)
        self.assertLess(out[1][0][0], native[0])
        np.testing.assert_array_equal(out[1][0], out[2][0])
        # Reversing the exchange closes a local short lookup.
        mate = ids.copy()
        mate[:40] += 400
        reverse = fixture(mate, 40, y, donor=ids[:40])
        self.assertEqual(reverse[0], views[2])
        self.assertEqual(reverse[1], views[1])
        self.assertEqual(reverse[2], views[0])

    def test_clip_and_short_crossing(self):
        ids, y = document()
        ids[37:45] = ids[-8:] = np.arange(20, 28)
        full, recent, swap = fixture(ids, 40, y)
        self.assertEqual([v[0][0][0][2] for v in (full, recent, swap)], [8, 5, 5])
        ids, y = document()
        ids[38:41] = ids[-3:] = [7, 8, 9]
        full, recent, swap = fixture(ids, 40, y)
        self.assertEqual(full[1][0][2], ((41, 141),))
        self.assertFalse(recent[1][0][2] or swap[1][0][2])
        self.assertEqual(recent[1][0][0], ((41, 141),))

    def test_no_future_and_no_false_postings(self):
        ids, y = document()
        ids[16:] %= 5
        y %= 7
        later = y.copy()
        later[115:] += 9
        loss = np.linspace(1., 450., 256)
        changed = loss.copy()
        changed[115:] = 1000.
        for a, b in zip(fixture(ids, 40, y), fixture(ids, 40, later), strict=True):
            self.assertEqual(a[0][:116], b[0][:116])
            self.assertEqual(a[1][:116], b[1][:116])
            original = measure._episode(loss, y.tolist(), *a, 128, 40)
            other = measure._episode(changed, later.tolist(), *b, 128, 40)
            np.testing.assert_array_equal(original[0][:115], other[0][:115])
        streams = [_rows(np.r_[ids, y]), _rows(np.r_[ids, y])]
        streams[0][0] = ((127, 9999, 4),)
        with self.assertRaises(ValueError):
            measure._lists(ids, ids[:40], y.tolist(), streams, 40)


def panel():
    # Generated engineering fixture with regular work counts. No endpoint captures.
    records = []
    for i in range(40):
        loss = np.full((5, 256), 3.5)
        loss[1:] -= np.array([.05, .11, .10, .12])[:, None]
        loss[2] -= (i % 13)/200
        counts = dict(exact=1, short=255, exact_votes=1, ties_kept=1, short_votes=255,
                      exact_supported=1, short_supported=255, opening_votes=0, crossing_votes=0)
        records.append((loss, np.ones((3, 256), bool), [counts]*3, np.zeros((3, 5))))
    result = stats.summarize(records)
    activity = dict(eligible=10200, views=dict(
        intact=dict(active=10200, covered=10200, keys=[dict(votes=10200)])))
    old = dict(arm="F2", positions=10**10, width=524288, opening=258048, step=11778, seed=42,
               split="development", population="constructed", select=False, pairs=20, targets=10240,
               implementation="0"*64, numpy="fixture", activity=dict(all=activity),
               results=dict(all=dict(levels=dict(backoff=result["levels"]["adaptive"]))))
    return dict(header(old), **result), old, result["levels"]["native"]


class Paired(unittest.TestCase):
    def test_frozen_observers_bind_without_scoring(self):
        from archive_calibration import run
        runner = run.previous.collect([], [])
        replay = run.bind(runner, archive=None, panel=None)
        self.assertIsNot(runner.__globals__, replay.__globals__)
        self.assertIs(runner.__globals__["archive"], run.source.archive)
        self.assertIsNone(replay.__globals__["panel"])
        self.assertIsNotNone(runner.__globals__["panel"])

    def test_direct_draws(self):
        x = np.random.default_rng(13).normal(size=(20, 3))
        x[:, 2] = np.repeat([.1, .2], 10)
        d = stats.paired(x)
        rng = np.random.default_rng(42)
        idx = np.c_[rng.integers(10, size=(10000, 10)), 10+rng.integers(10, size=(10000, 10))]
        b = x[idx].mean(1)
        err = np.abs(b-x.mean(0))
        scales = b.std(0, ddof=1)
        q = np.max(err[:, :2]/scales[:2], axis=1)
        self.assertAlmostEqual(d["critical"], np.quantile(q, .95))
        self.assertAlmostEqual(d["radius"], np.quantile(err.max(1), .95))
        self.assertEqual(d["decision"]["exchange"], "unresolved")
        self.assertFalse(d["decision"]["extra_history"])
        effect = d["contrasts"]["adaptive"]
        self.assertAlmostEqual(effect["trimmed"], np.sort(x[:, 0])[:-3].mean())
        self.assertEqual(stats.paired(np.ones((20, 3)))["critical"], 0.)

    def test_public_checks(self):
        data, old, native = panel()
        table.reconcile(data, old, native)
        self.assertEqual(data["decision"]["adaptive"], "gain")
        with patch.object(table, "verify", return_value=data):
            self.assertIn("direction", table.render(None, "x").lower())
        for path in (("views", "intact", "counts", "exact"),
                     ("views", "recent", "counts", "crossing_votes"),
                     ("views", "exchange", "audit", "pair_regret"),
                     ("contrasts", "exchange", "scale"),
                     ("contrasts", "adaptive", "trimmed"),
                     ("contrasts", "recent", "contributions", "supported", "mean"),
                     ("contrasts", "recent", "sensitivity95", 0),
                     ("contrasts", "adaptive", "band95", 1),
                     ("decision", "extra_history"), ("seed",), ("levels", "native", "mean")):
            obj = deepcopy(data)
            cursor = obj
            for part in path[:-1]:
                cursor = cursor[part]
            cursor[path[-1]] += 5
            with self.subTest(path=path), self.assertRaises(ValueError):
                table.reconcile(obj, old, native)


if __name__ == "__main__":
    unittest.main()
