"""Standard-library fixtures and clocks, with no model dependency."""
from copy import deepcopy
import unittest

from first_latency import CASES, ROUNDS, ORDERS, fixture, provenance, summarize, verify
from first_latency.table import render


def example():
    controls = {}
    for i, name in enumerate(CASES):
        controls[name] = {}
        for k, n in ROUNDS.items():
            sig = str(i*2+n)*64
            controls[name][k] = dict(signature=sig, explicit=sig, prefill_queries=0,
                                     queries=n, readers=1)
    pairs = []
    for i, (name, keys) in enumerate(ORDERS):
        runs = []
        for k in keys:
            t = (i+1 if k == "L" else 1)
            runs.append(dict(key=k, cpu=[t]*4, wall=[2*t]*4, signature=controls[name][k]["signature"]))
        pairs.append(dict(case=name, runs=runs))
    return dict(identity=provenance(), controls=controls, pairs=pairs, summary=summarize(pairs),
                runtime=dict(python="3", torch="2", cpu_capability="test"))


class Evidence(unittest.TestCase):
    def test_balanced(self):
        for name in CASES:
            self.assertEqual([pair for pair in ORDERS if pair[0] == name].count((name, "LS")), 2)
            self.assertEqual([pair for pair in ORDERS if pair[0] == name].count((name, "SL")), 2)
        x, y = fixture("absent")
        z, w = fixture("repeat")
        self.assertEqual(y, w)
        self.assertEqual(y, x[48:56])
        self.assertEqual(len(x), 16128)
        self.assertEqual(z[-16:], z[32:48])
        self.assertTrue(set(x[-16:]).isdisjoint(x[:-16]))
        self.assertEqual(x[:32] + x[48:], z[:32] + z[48:])

    def test_arithmetic(self):
        data = example()
        clock = verify(data)["summary"]["all"]
        self.assertEqual(clock["cpu"]["total"]["ratio"], dict(median=4.5, minimum=1, maximum=8))
        self.assertEqual(clock["cpu"]["total"]["delta_ns"]["median"], 14)
        self.assertEqual(clock["wall"]["through_first"]["live_ns"], 27)
        self.assertIn("4.50000", render(data, "d"*64))

    def test_reject(self):
        sample = example()
        for mutate in (
            lambda d: d["pairs"].pop(),
            lambda d: d["pairs"][1]["runs"].reverse(),
            lambda d: d["pairs"][0]["runs"][0]["cpu"].__setitem__(0, True),
            lambda d: d["pairs"][0]["runs"][0]["wall"].__setitem__(0, 0),
            lambda d: d["controls"]["absent"]["S"].update(queries=2),
            lambda d: d["controls"]["repeat"]["L"].update(explicit="d"*64),
            lambda d: d["pairs"][0]["runs"][0].update(signature="f"*64),
            lambda d: d["identity"].update(step=11394),
            lambda d: d["summary"]["repeat"]["cpu"]["total"]["delta_ns"].update(median=0),
        ):
            altered = deepcopy(sample)
            mutate(altered)
            with self.assertRaises(ValueError):
                verify(altered)

    def test_pair_before_median(self):
        data = example()
        for i, pair in enumerate(data["pairs"]):
            for r in pair["runs"]:
                if r["key"] == "S":
                    r["cpu"] = [2 if i < 4 else 1]*4
        cell = summarize(data["pairs"])["all"]["cpu"]["total"]
        self.assertEqual(cell["ratio"]["median"], 3.5)
        self.assertNotEqual(cell["ratio"]["median"], cell["live_ns"]/cell["single_ns"])
