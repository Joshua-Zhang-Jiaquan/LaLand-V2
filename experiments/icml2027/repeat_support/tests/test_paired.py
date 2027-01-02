import json
import unittest

import numpy as np

from repeat_support import READERS
from repeat_support.paired import compare, table


def data(scoring=True, conflict=False, fixed=False):
    cols = np.broadcast_to(np.arange(256), (64, 256))
    variable = (cols < np.arange(64)[:, None] + 90) if not fixed else cols < 128
    masks = {k: variable.copy() for k in READERS}
    repeated = cols < 240
    masks["X"] = repeated.copy()
    gain = variable if scoring else (~variable & repeated)
    hits = (~variable & repeated) if conflict else gain
    x = (1 + cols / 256.).copy()
    loss = {r: x + gain for r in READERS}
    loss["X"] = x
    hit = {r: np.zeros_like(repeated) for r in READERS}
    hit["X"] = hits.copy()
    return loss, hit, masks, repeated


class Paired(unittest.TestCase):
    def test_scoring(self):
        inputs = data()
        d = compare(*inputs)
        self.assertEqual(len(d["effects"]), 40)
        self.assertEqual(d["decision"]["priority"], "scoring")
        self.assertEqual(d["effects"][0]["mean"], inputs[2]["R"].mean())
        self.assertEqual(d["effects"][0]["mean"], d["effects"][5]["mean"])
        self.assertEqual(table(d), table(json.loads(json.dumps(d))))

    def test_access(self):
        x = compare(*data(scoring=False))
        self.assertEqual(x["decision"]["priority"], "access")
        self.assertGreater(x["effects"][2]["simultaneous"][0], 0.)
        self.assertLess(x["effects"][4]["simultaneous"][1], 0.)

    def test_conflicting_metrics(self):
        d = compare(*data(conflict=True))
        self.assertEqual(d["decision"], dict(nats="scoring", fraction="access", priority="unresolved"))

    def test_constant(self):
        d = compare(*data(fixed=True))
        self.assertIsNone(d["critical"])
        self.assertTrue(all(e["descriptive"] for e in d["effects"]))
        self.assertEqual(d["decision"]["priority"], "unresolved")
        d["decision"]["priority"] = "scoring"
        with self.assertRaises(ValueError):
            table(d)

    def test_forged_interval(self):
        d = compare(*data())
        d["effects"][0]["simultaneous"][1] += .04
        with self.assertRaises(ValueError):
            table(d)
