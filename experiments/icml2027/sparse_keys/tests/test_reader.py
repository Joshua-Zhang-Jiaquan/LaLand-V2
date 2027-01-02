"""Reader integration, independent prefix masks and charging for stored history."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import rate_archive
from rate_archive import codec
from sparse_keys import ARMS, Reader, budget, oracle, report, route, select


def make_book():
    blocks = []
    for k, axes in ((4, 160), (2, 320)):
        levels = np.arange(2**k, dtype=np.float32) - (2**(k - 1))
        levels = np.tile(levels, (axes, 1))
        blocks.append(codec.Block(k, levels[:, :-1] + .5, levels))
    return codec.Book("M", np.ones(640, np.float32), np.eye(640, 480, dtype=np.float32),
                      tuple(blocks))


class Checks(unittest.TestCase):
    def test_preserves_writes_and_local_reader(self):
        a = rate_archive.Archive("M", make_book(), np.zeros((12288, 160), np.uint8),
                                 np.arange(12288).astype(np.uint8))
        with self.assertRaises(ValueError):
            select(a, "M")
        with self.assertRaises(ValueError):
            select(replace(a, name="T"), "S")
        self.assertIs(Reader.address, rate_archive.Reader.address)
        self.assertIs(Reader.evidence, rate_archive.Reader.evidence)
        self.assertIs(Reader.build, rate_archive.Reader.build)
        q = np.ones((2, 640), np.float32)
        for policy in ARMS:
            p = select(a, policy)
            self.assertIs(p.book, a.book)
            self.assertEqual(p.policy, policy)
            np.testing.assert_array_equal(a.old(), p.old())
            np.testing.assert_array_equal(a.values, p.values)
            with self.assertRaises(ValueError):
                p.values.flags.writeable = True
            with patch.object(route, "scores", return_value=0) as score:
                self.assertEqual(p.dot(q), 0)
                score.assert_called_once_with(a.book, p.values, q, policy)

    def test_unrestricted_oracle(self):
        b = make_book()
        rng = np.random.default_rng(146482)
        keys = rng.integers(0, 256, (48, 160), np.uint8)
        q = rng.standard_normal((35, 640)).astype(np.float32)
        q[0] = 0.
        q[1, :128] = 0.
        q[2, :160] = 0.
        dense = oracle.prefixes(b, keys, q)
        np.testing.assert_array_equal(dense[480], codec.scores(b, keys, q))
        for name in ARMS:
            result = route.scores(b, keys, q, name)
            self.assertEqual(oracle.check(name, result, dense), 48 * 35)
            result[1, 1] += .5
            with self.assertRaisesRegex(ValueError, "address mismatch"):
                oracle.check(name, result, dense)
        with self.assertRaises(ValueError):
            oracle.check("S", np.ma.array(dense[160]), dense)

    def test_costs(self):
        self.assertEqual(ARMS, report.PATHS[7:])
        standard = budget.count("M")
        for name in ARMS:
            c = budget.count(name)
            for k in ("archive", "shared", "other", "total", "query_mac", "write_mac"):
                self.assertEqual(c[k], standard[k])
            n = 64 if name == "C" else 80
            self.assertEqual(c["gather_add"], 258 * 12288 * n)
        self.assertEqual(budget.count("S")["middle"], 2048)
        self.assertEqual(budget.count("Cascade")["middle"], 4608)
        self.assertEqual(budget.count("Cascade")["last"], 1536)
        self.assertEqual(budget.count("Rotate")["ranked"], 12288)
        self.assertEqual(budget.count("Recent")["ranked"], 0)
        self.assertEqual(budget.count("Stride")["ranked"], 0)
        self.assertLess(budget.count("H")["total"], standard["total"])
        for n in (24, 48, 12288):
            for arm in ("S", "H", "Rotate", "Stride", "Recent", "P", "Cascade"):
                self.assertEqual(budget.count(arm, n, 1)["gather_add"], n * 80)
        for n in (0, 12, 49, 24., True):
            with self.assertRaises(ValueError):
                budget.count("S", n)
        self.assertEqual(budget.render(), (Path(__file__).parents[1] / "BUDGET.md").read_text())
