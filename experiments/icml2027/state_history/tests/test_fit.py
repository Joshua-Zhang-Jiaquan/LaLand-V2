"""Independently enumerate finite booking states around every published cutoff."""

from fractions import Fraction as F
from itertools import product
from math import ceil
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import json
import unittest

from state_history import analyze, scenarios
from state_history.evidence import ROOT, boundaries, residuals


def minimum_peak(n, group, q, fixed):
    # Forward reachability over prefix lengths, independent of the backwards greedy fit.
    chains = []
    for arm in range(n):
        chain = []
        for i, w in enumerate(group):
            rate = fixed if arm == 0 and fixed and i < 2 else F(q)
            charge = w.v / rate + w.t
            if i % 2:
                d = F(w.p, 60) / rate
                minutes = max(ceil(charge / 60), ceil(20 + F(21, 20) * d))
                if minutes > min(2880, ceil(45 + F(29, 20) * d)):
                    return None
            else:
                minutes = 180 if i == 0 else 300
            if charge > minutes * 60:
                return None
            chain.append((charge, minutes * 60))
        chains.append(chain)
    best = {(0,) * n: (0, 0)}
    for state in product(range(5), repeat=n):
        paid, peak = best[state]
        for arm, i in enumerate(state):
            if i == 4:
                continue
            charge, hold = chains[arm][i]
            nxt = state[:arm] + (i + 1,) + state[arm + 1:]
            candidate = max(peak, paid + hold + 45)
            if nxt not in best or candidate < best[nxt][1]:
                best[nxt] = paid + charge, candidate
    return best[(4,) * n][1]


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = analyze()

    def test_fit_and_predecessor(self):
        r = self.results
        models = scenarios(r["clocks"])
        for fixed, stats in [(None, r["uniform"]), (r["rates"]["Graph"], r["fixed"]["Graph"])]:
            for n, row in stats.items():
                for name, v in row.items():
                    with self.subTest(n=n, name=name, fixed=fixed):
                        group, q = models[name][4:8], v["booking"]
                        self.assertGreaterEqual(v["spare"], 0)
                        if name != "Illustrative":
                            self.assertEqual(v["overhead"], n * sum(w.t for w in group))
                        self.assertEqual(minimum_peak(n, group, q, fixed), 50692 - v["spare"])
                        before = minimum_peak(n, group, q - 1, fixed)
                        self.assertTrue(before is None or before > 50692)

    def test_units_and_totals(self):
        r = self.results
        self.assertEqual(r["hours"]["finalist"] * 450, 50692)
        self.assertEqual(r["hours"]["qr7"] * 450, 4 * 2870 * 60)
        self.assertEqual(r["rates"], {"Graph": F(209715200) / F("1523.728268966")})
        model = scenarios(r["clocks"])["Historical"][4:8]
        self.assertTrue(all(w.v == w.p for w in model))
        self.assertEqual(sum(w.t for w in model), F("1456.659979574186125"))
        self.assertEqual([r["uniform"][n]["Historical"]["booking"] for n in (2, 3, 4)],
                         [92174, 142418, 200519])
        self.assertEqual(r["pressure"]["Graph"]["Zero"]["rate"], 1047816)
        self.assertIsNone(r["pressure"]["Graph"]["Historical"]["rate"])

    def test_chain_and_gap(self):
        bills = json.loads((ROOT / "stage_account/evidence.json").read_bytes())
        receipts = boundaries(ROOT / "boundary_snapshot/evidence")
        bill = bills["F1"][1]
        for k, value in (("parent", "0" * 64), ("through", 11394), ("billed_ms", 1)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                residuals(dict(bills, F1=[None, {**bill, k: value}, *bills["F1"][2:]]), receipts)

    def test_missing_or_tampered_boundary(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            folder = copytree(ROOT / "boundary_snapshot/evidence", Path(tmp) / "receipts")
            last = folder / "H2-11778.json"
            last.write_bytes(last.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                boundaries(folder)
            last.unlink()
            with self.assertRaises(ValueError):
                boundaries(folder)
