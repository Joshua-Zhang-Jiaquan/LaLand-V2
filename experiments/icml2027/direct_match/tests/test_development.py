"""Paired generated outcomes and document accounting. No development file is opened."""

import unittest

import numpy as np

from content_reader import panel
from evaluation import linked
from direct_match import decisions as d, generation as g, text, worker

OFF = d.Choice(False, False, False, 0, False)
BOTH = d.Choice(False, True, True, 4, True)
LOCAL = d.Choice(False, True, False, 5, False)
JOINT = d.Choice(True, False, False, 0, True)


def _out(success):
    return dict(exact=int(success), first=int(success), causal_nll=1.0 if success else 5.0)


def _entry(raw, mixed, width=4):
    return dict(native=_out(raw), mixed=_out(mixed), tokens=width)


class Decisions(unittest.TestCase):
    def test_strict(self):
        for args in [
            (0, False, False, 0, False),
            (True, True, True, 4, False),
            (False, False, True, 0, True),
            (False, True, True, 0, False),
            (False, False, False, 2, False),
            (False, True, True, True, False),
        ]:
            with self.assertRaises(ValueError):
                d.Choice(*args)
        for choice, expected in [
            (OFF, (0, 0, 0, 0)),
            (BOTH, (0, 0, 1, 1)),
            (LOCAL, (0, 0, 1, 0)),
            (JOINT, (0, 2, 2, 2)),
        ]:
            self.assertEqual(choice.codes(), expected)

    def test_extra_cost(self):
        row = d.counts([OFF, BOTH, LOCAL, JOINT])
        self.assertEqual(row["queries"], 4)
        self.assertEqual(row["lexical_pointer_on_decline"], 3)
        self.assertEqual(row["distinct_companion_on_decline"], 1)
        self.assertEqual(row["singleton_bucket_reads"], 9)
        self.assertEqual(row["singleton_total"], 2)
        self.assertEqual(row["local_total"], 3)
        self.assertEqual(row["vetoes"], 1)

    def test_authenticated_positions(self):
        prefix = np.arange(96, dtype=np.int64)
        prefix[-16:-9] = prefix[:7]
        routes = d.ConditionalIndex().extend(prefix).compare_routes()
        proposed = prefix[7:11]
        got = d.decide(prefix, routes.lexical, routes.protected, False, proposed)
        self.assertTrue(got.singleton)
        self.assertEqual(got.probes, 6)
        joint = d.decide(prefix, routes.lexical, routes.protected, True, proposed)
        self.assertFalse(joint.local)
        with self.assertRaisesRegex(ValueError, "pair"):
            d.decide(prefix, tuple(reversed(routes.lexical)), routes.protected, False, proposed)


class Answers(unittest.TestCase):
    def test_direction_and_net(self):
        a, b = (_entry(False, True), _entry(True, False))
        p, q = g.pair(a, b, BOTH)
        self.assertIs(p["mixed"], a["native"])
        self.assertIs(q["mixed"], a["mixed"])
        p, q = g.pair(a, b, JOINT)
        self.assertIs(p["mixed"], b["mixed"])
        self.assertIs(q["mixed"], b["mixed"])
        trial = g.pair(a, b, BOTH) + g.pair(_entry(True, False), b, BOTH)
        net = g._counts([trial], True)
        self.assertEqual(net["total"], [-1, -1, 1, 1])
        self.assertEqual(net["changes"][g.PRIMARY]["double_wins"], 1)

    def test_stratified_panel(self):
        a, b = ({"linked": [], "single": []} for _ in range(2))
        flags = []
        for name in linked.LANGUAGES:
            for task in linked.TASKS:
                for i in range(4):
                    for row in (a, b):
                        row["linked"].append(
                            dict(
                                domain=name,
                                task=task,
                                doc=i,
                                answers=[_entry(False, True, 3 if j % 2 else 4) for j in range(16)],
                            )
                        )
                    flags.extend([BOTH, JOINT, OFF, LOCAL] * 4)
        for name in linked.LANGUAGES:
            for i in range(20):
                for row in (a, b):
                    row["single"].append(
                        dict(
                            identity=dict(domain=name, index=i),
                            scores={k: _entry(False, k == "original") for k in panel.CONDITIONS},
                        )
                    )
                flags.extend([BOTH if i < 15 else LOCAL] * 6)
        result = g.apply(a, b, flags)
        self.assertTrue(result["generation_component_passed"])
        self.assertEqual(result["column_order"], ["lexical_neural", "joint", "local", "singleton"])
        self.assertEqual(result["independent_net"]["estimate"], 0.75)
        self.assertEqual(result["single"]["net"]["counts"]["total"], [0, 0, 40, 30])
        self.assertEqual(result["linked"]["overall"]["counts"]["total"], [0, 128, 384, 256])
        self.assertEqual(result["linked"]["overall"]["counts"]["answer_tokens"], 512 * 7 // 2)
        b["single"][-1]["identity"]["index"] = -1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            g.apply(a, b, flags)


class Text(unittest.TestCase):
    def setUp(self):
        self.a = dict(native_nll=256.0, mixed_nll=272.0)
        self.b = dict(native_nll=104.0, mixed_nll=512.0)
        self.blocks = [[32.0] * 8, [32.0, 48.0] + [32.0] * 6, [64.0] * 8]

    def test_mixed(self):
        flags = [JOINT, LOCAL, BOTH] + [OFF] * 5
        values, mixed = text._one(self.a, self.b, flags, lambda *args: self.blocks, 4096, 7)
        self.assertTrue(mixed)
        self.assertEqual(values, [256.0, 288.0, 304.0, 288.0])
        with self.assertRaisesRegex(ValueError, "required"):
            text._one(self.a, self.b, flags, None, 4096, 7)
        self.blocks[1][5] += 0.001
        with self.assertRaisesRegex(ValueError, "totals"):
            text._one(self.a, self.b, flags, lambda *args: self.blocks, 4096, 7)

    def test_uniform(self):
        for mark, expected in (
            (JOINT, [256.0, 512.0, 512.0, 512.0]),
            (BOTH, [256.0, 256.0, 272.0, 272.0]),
            (OFF, [256.0] * 4),
            (LOCAL, [256.0, 256.0, 272.0, 256.0]),
        ):
            self.assertEqual(
                text._one(self.a, self.b, [mark] * 8, None, 4096, 3), (expected, False)
            )

    def test_paired_lengths(self):
        native, protected, flags = {}, {}, {}
        for n in (4096, 16384):
            native[str(n)] = []
            protected[str(n)] = []
            for i in range(256):
                info = dict(fingerprint=f"{n}-{i}", suffix=str(i))
                native[str(n)].append(dict(**self.a, **info))
                protected[str(n)].append(dict(**self.b, **info))
            flags[n] = [[BOTH] * 8] + [[OFF] * 8 for _ in range(255)]
        result = text.apply(native, protected, flags, None)
        self.assertEqual(result["short_minus_full"]["contrasts"][g.PRIMARY]["ci95"], [0.0, 0.0])
        self.assertTrue(result["text_component_passed"])
        self.assertEqual(result["4096"]["full"]["contrasts"][g.PRIMARY]["estimate"], 16 / 65536)
        flags[16384] = [[BOTH] * 8 for _ in range(256)]
        self.assertFalse(text.apply(native, protected, flags, None)["text_component_passed"])
        protected["16384"][-1]["suffix"] = "wrong"
        with self.assertRaisesRegex(ValueError, "suffix"):
            text.apply(native, protected, flags, None)

    def test_parent(self):
        def cells(v):
            return {
                "cells": {k: dict(estimate=v, ci95=[0.0, 1.0]) for k in ("lexical_neural", "joint")}
            }

        worker.agree(cells(1.0), cells(1.0))
        with self.assertRaisesRegex(ValueError, "estimate"):
            worker.agree(cells(1.0), cells(0.0))
