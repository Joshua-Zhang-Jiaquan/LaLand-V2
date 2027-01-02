"""Independent paired draws and reporting on invented per-request clocks."""

from collections import Counter
from copy import deepcopy
from itertools import pairwise
from unittest import TestCase
from unittest.mock import patch
import json

import numpy as np

from query_latency import PATHS, header, parent, schedule, wire
from query_latency import stats, table


def fixtures():
    blocks = []
    for d, j, _, order in schedule():
        i = 4*d+j
        runs = []
        for path in order:
            factor = dict(N4q1=2, N4q2=3, C16q1=2+(i % 5)**2, C16q2=4+i)[path]
            nll = 33.0*(1+i+(i/16 if path.endswith("q1") else 0))
            runs.append(dict(path=path, cpu=[n*factor for n in (1, 5, 9, 12, 23, 27)],
                             wall=[n*(i+1) for n in (1, 2, 5, 9, 10, 12)],
                             nll=nll, hits=i, index_bytes=stats.INDEX[path],
                             trace="private"))
        blocks.append(dict(domain=d, slot=j, runs=runs))
    return blocks


class Stats(TestCase):
    def test_panel_and_order(self):
        sequence = list(schedule())
        self.assertEqual(len(sequence), 16)
        self.assertEqual(len({r[2]//2 for r in sequence}), 16)
        self.assertEqual(header()["queries_per_request"], [2, 4, 2, 4])
        for domain in range(4):
            rows = [r for r in sequence if r[0] == domain]
            self.assertEqual([r[2]-domain*60 for r in rows], [7, 21, 37, 51])
            orders = [r[3] for r in rows]
            for v in zip(*orders, strict=True):
                self.assertEqual(set(v), set(PATHS))
            self.assertEqual(Counter(pair for o in orders for pair in pairwise(o)),
                             {(a, b): 1 for a in PATHS for b in PATHS if a != b})

    def test_control_intervals_and_coupled_draws(self):
        data = stats.summarize(fixtures())
        self.assertNotIn("private", json.dumps(data))
        self.assertEqual(data["paths"]["N4q1"]["hits"], 120)
        ids = np.arange(16).reshape(4, 4)
        ratio = (4+ids)/(2+(ids % 5)**2)
        order = np.random.default_rng(42).integers(0, 4, size=(10000, 4, 4))

        def boot(array):
            return np.hstack([row[order[:, d]] for d, row in enumerate(array)])

        samples = np.median(boot(ratio), axis=1)
        first = data["ratios"]["cpu"][stats.FOCUS]["eight"]
        self.assertEqual(first["ci975"], np.quantile(samples, (.0125, .9875)).tolist())
        pair = data["paired"]["C16"]
        self.assertEqual(pair["cpu"]["open_1"]["ci95"],
                         np.quantile(samples, (.025, .975)).tolist())
        self.assertEqual(pair["cpu"]["open_33"]["median"], float(np.median(ratio)))
        self.assertEqual(pair["delta_nll"]["mean"], 7.5/16)
        self.assertEqual(pair["delta_nll"]["ci95"],
                         np.quantile(boot(ids/16).mean(axis=1), (.025, .975)).tolist())
        self.assertEqual(data["paired"]["N4"]["cpu"]["closed"]["ci95"], [1.5, 1.5])
        self.assertEqual(pair["wall"]["open_1"]["faster"], 0)

    def test_strict_decisions(self):
        values = fixtures()
        for b in values:
            d = {r["path"]: r for r in b["runs"]}
            d["C16q1"]["cpu"] = [10, 20, 30, 50, 55, 60]
            # 12 strict wins split evenly across domains. One all-tie domain at close.
            d["C16q2"]["cpu"] = [10, 20, 35 if b["slot"] else 25,
                                 50, 55, 65 if b["domain"] else 60]
        data = stats.summarize(values)
        self.assertEqual(data["decision"], dict(eight=False, closed=True))
        self.assertEqual(data["ratios"]["cpu"][stats.FOCUS]["eight"]["ci975"][0], 1.)
        data["decision"]["eight"] = True
        with self.assertRaises(ValueError):
            stats.validate(data)

    def test_cannot_change_order_membership_or_increment(self):
        for corrupt in (lambda b: b[0]["runs"].reverse(),
                        lambda b: b[1]["runs"][0].update(index_bytes=100),
                        lambda b: b[2]["runs"][0].update(nll=float("inf")),
                        lambda b: b[3]["runs"][0]["cpu"].__setitem__(1, 0),
                        lambda b: b.pop()):
            f = fixtures()
            corrupt(f)
            with self.assertRaises(ValueError):
                stats.summarize(f)
        report = stats.summarize(fixtures())
        report["paired"]["N4"]["cpu"]["closed"]["median"] += 0.01
        with self.assertRaises(ValueError):
            stats.validate(report)

    def test_public_shape_pins_and_intact_controls(self):
        previous = parent()
        report = stats.summarize(fixtures())
        z = dict(header(), summary=report, max_error=0., receipt="f"*64,
                 runtime=previous["runtime"], setups=previous["setups"])
        with self.assertRaisesRegex(ValueError, "intact aggregate"):
            table.validate(z)
        # A generated report can render only by substituting generated comparison scores.
        for family in stats.FAMILIES:
            previous["summary"]["paths"][family] = deepcopy(report["paths"][family+"q2"])
        with patch.object(table, "parent", return_value=previous):
            text = table.render(json.loads(wire(z)))
            self.assertIn("open_33", text)
            self.assertNotIn("private", text)
            for changed in [dict(z, plan="1"*64), dict(z, runtime={}),
                            dict(z, max_error=1e-9), dict(z, setups=[]),
                            dict(z, individual=[])]:
                with self.assertRaises(ValueError):
                    table.validate(changed)
