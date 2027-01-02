"""Generated numerical and refusal tests for the descriptive diagnostic."""

import unittest
from unittest.mock import patch

import numpy as np

from rate_kernel import geometry as g
from rate_kernel import measure as m


def evidence():
    summary = g.original()
    out = {}
    for i in m.HISTORIES:
        terms = {k: dict(maximum=float(v["maximum"]), outside=v["outside"]) if i == 0
                 else dict(maximum=0., outside=0) for k, v in summary["errors"].items()}
        out[i] = dict(largest_reference=summary["largest_reference"], errors=terms)
    return out


def times():
    order = {"Q": (10, 10), "Python": (20, 20), "Compiled": (1, 2)}
    return {i: {kind: [{k: order[k] for k in seq} for seq in m.schedule(i, kind)]
                for kind in m.SHAPES} for i in m.HISTORIES}


class TestGeometry(unittest.TestCase):
    def test_reference(self):
        x = np.zeros((7, 640), np.float32)
        x[:, 0] = np.arange(-3, 4, dtype=np.float32)
        q = np.zeros((1, 640), np.float32)
        q[0, 0] = 80.
        z = x / np.float32(np.sqrt(640))
        s = m.direct(z, q)
        batch = s.copy()
        batch[0, -1] += 1.e-4
        a = g.diagnose(x, z, q, s, batch)
        self.assertEqual(a["largest_reference"], .375)
        self.assertEqual(a["errors"]["single_vs_reference"]["outside"], 0)
        for k in ("single_vs_batch", "batch_vs_reference", "duplicated_vs_batch"):
            self.assertEqual(a["errors"][k]["outside"], 1)

    def test_bound(self):
        self.assertEqual(g.discrepancy(np.array([-g.LIMIT, g.LIMIT]))["outside"], 0)
        self.assertEqual(g.discrepancy(np.array([np.nextafter(g.LIMIT, np.inf)]))["outside"], 1)
        for bad in (np.nan, np.inf):
            with self.assertRaises(ValueError):
                g.discrepancy(np.array([bad]))

    def test_replay(self):
        self.assertEqual(g.confirm(evidence()), g.INCIDENT)
        for field, value in (("outside", 2), ("maximum", 0.), ("maximum", np.nan), ("outside", True)):
            rec = evidence()
            rec[0]["errors"]["single_vs_batch"][field] = value
            with self.assertRaises(ValueError):
                g.confirm(rec)

    def test_roster(self):
        for data in (dict(reversed(evidence().items())), dict(list(evidence().items())[:-1])):
            with self.assertRaises(ValueError):
                g.confirm(data)

    def test_no_promotion_even_when_fast(self):
        r = g.summarize(times(), evidence())
        self.assertFalse(r["advance"])
        self.assertNotIn("decisions", r)
        self.assertEqual(r["compared"], 1296)
        self.assertIn("diagnostic", g.render(r))
        with self.assertRaises(ValueError):
            g.render(dict(r, advance=True))

    def test_shape_rejected(self):
        v = np.empty((3, 1), dtype=np.float32)
        with self.assertRaises(ValueError):
            g.diagnose(v, v, v, v, v)

    def test_anchor_checked_before_warmup(self):
        x = np.broadcast_to(np.zeros(640, np.float32), (12288, 640))
        q = np.zeros((258, 640), np.float32)
        codes = np.empty((12288, 160), np.uint8)
        anchor = np.zeros((258, 12288), np.float32)
        anchor[0, 0] = np.float32(-0.)
        book = type("Book", (), dict(name="M"))()
        with patch.object(m, "measure") as invoke, self.assertRaisesRegex(ValueError, "score changes"):
            g.observe(None, book, codes, x, q, anchor, 0)
        invoke.assert_not_called()
