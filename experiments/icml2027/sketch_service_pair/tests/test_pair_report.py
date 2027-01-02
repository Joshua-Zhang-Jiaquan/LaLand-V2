"""Generated private rows exercise the actual pair audit. No timer or reader is invoked."""

from copy import deepcopy
import json
from math import floor
from unittest import TestCase

import numpy as np

from confirmation_training.binding import bind
import sketch_service_pair as pair
from sketch_service_pair.report import _checked, render, summarize, validate


def _data(change=None, *, repeat_prefix=False):
    triples = []
    for i in range(16):
        words = np.arange(16384, dtype=np.uint32)
        words[0] = 101 if repeat_prefix else i
        words[16128:16161] = np.arange(33) + 70 + i
        words[16161:] = np.iinfo(np.uint32).max
        words.setflags(write=False)
        y = words[16128:16161]
        case = pair.identity(i, words)
        first = case["order"][0] == "original"
        control = dict(native_calibrated=[[t, 1., t, 1.] for t in range(33)],
                       GL=[[t, 1.] for t in range(33)],
                       GR=[[int(w) + i % 2, .5] for w in y], maximum_law_error=(i+1)*1.e-15,
                       emissions=f"{2*i:064x}", states=f"{2*i+1:064x}")
        pin = pair._reference(control, y)
        block = dict(case)
        for k, arm in enumerate(("original", "optimized")):
            serial = [[t, 1., pred, nll] for t, (pred, nll) in enumerate(control["GR"])]
            if i == k:
                serial[2][3] += (k+1)*2.**-44
            cpu, wall = [], []
            for j in range(6):
                unit = (10000 + 100*i)*4**j
                a, b = (120 + 13*i % 35 + j*2, 80 + 7*i % 31 + j)
                if change is not None:
                    a, b = change(i, j)
                cpu.append(unit * (a, b)[k])
                wall.append(unit * (120 if first else 80, 100)[k])
            run = dict(path="GR", cpu=cpu, wall=wall, index_bytes=7333976,
                       serial=serial, **pair.service.totals(serial, y))
            block[arm] = dict(run, witness=pair._receipt(arm, case, pin, run))
        triples.append((words, control, block))
    return triples


def _quantile(sorted_values, p):
    x = p * (len(sorted_values) - 1)
    j = floor(x)
    return sorted_values[j] + (x - j)*(sorted_values[j+1] - sorted_values[j])


def _reference_medians(data, column):
    values = [p["original"]["cpu"][column]/p["optimized"]["cpu"][column] for _, _, p in data]
    # Independent scalar draws-to-documents mapping and even-sample median.
    draws = np.random.Generator(np.random.PCG64(42)).integers(4, size=(10000, 16))
    dist = []
    for slots in draws:
        sample = sorted(values[4*int(slot) + j//4] for j, slot in enumerate(slots))
        dist.append((sample[7] + sample[8])/2)
    return sorted(dist)


class Aggregate(TestCase):
    def test_identity_checks_each_triple_and_protects_private_records(self):
        triples = _data()
        audited = []

        def observe(p, i, words, control):
            audited.append(i)
            return pair.audit(p, i, words, control)

        s = bind(summarize, _checked=bind(_checked, audit=observe))(triples)
        self.assertEqual(audited, list(range(16)))
        self.assertEqual((s["pairs"], s["requests"], s["targets_per_arm"]), (16, 32, 528))
        self.assertEqual(s["errors"], dict(law=16.e-15, original=2.**-44, optimized=2.**-43,
                                           between=2.**-43, byte_differences=2))
        for arm in ("original", "optimized"):
            p = s["paths"][arm]
            self.assertEqual((p["hits"], p["accuracy"]), (264, .5))
            self.assertAlmostEqual(p["nll"], 264.)
            self.assertAlmostEqual(p["mean_nll"], .5)
        packed = json.dumps(s, allow_nan=False, sort_keys=True)
        doc = render(s)
        self.assertEqual(packed, json.dumps(s, sort_keys=True))
        self.assertEqual(doc, render(json.loads(packed)))
        self.assertTrue(doc.endswith("\n"))
        self.assertEqual(doc.count("97.5% ["), 2)
        self.assertEqual(doc.count(" 95% ["), 10)
        for word in ("Local CPU criterion met", "PCG64", "528", "7,333,976", "Original first"):
            self.assertIn(word, doc)
        for key in ("index", "stream", "slot", "witness", "serial", "emissions", "states"):
            self.assertNotIn(json.dumps(key), packed)
        for _, c, p in triples:
            for pin in (c["states"], c["emissions"], p["stream"], p["optimized"]["witness"]["digest"]):
                self.assertNotIn(pin, packed + doc)
        # No positions, predictions or document vectors in the public schema.
        def compact(node):
            if isinstance(node, dict):
                for v in node.values():
                    compact(v)
            elif isinstance(node, list):
                self.assertEqual(len(node), 2)
                self.assertTrue(all(type(r) is float for r in node))
            else:
                self.assertIn(type(node), (int, float, bool))
        compact(s)

    def test_draw_mapping_linear_intervals_and_quantiles(self):
        triples = _data()
        s = summarize(triples)
        for j, cut in enumerate(("prefill", "1", "8", "32", "33", "release")):
            for clock in ("cpu", "wall"):
                cell = s["clocks"][clock][cut]
                key = "ci975" if clock == "cpu" and j in (2, 5) else "ci95"
                self.assertIn(key, cell)
                for arm in ("original", "optimized"):
                    ns = sorted(p[arm][clock][j] for _, _, p in triples)
                    self.assertEqual(cell[arm]["total_ns"], sum(ns))
                    for q, p in (("p50_ms", .5), ("p95_ms", .95)):
                        self.assertAlmostEqual(cell[arm][q], _quantile(ns, p)/1e6)
                pairs = [(p["original"][clock][j], p["optimized"][clock][j]) for _, _, p in triples]
                self.assertEqual(cell["ratio"], sum(x for x, y in pairs)/sum(y for x, y in pairs))
                self.assertAlmostEqual(cell["median_pair_ratio"],
                                       _quantile(sorted(x/y for x, y in pairs), .5))
            dist = _reference_medians(triples, j)
            tail, key = (.0125, "ci975") if j in (2, 5) else (.025, "ci95")
            expected = [_quantile(dist, q) for q in (tail, 1-tail)]
            for actual, ref in zip(s["clocks"]["cpu"][cut][key], expected, strict=True):
                self.assertAlmostEqual(actual, ref, places=14)

    def test_order_and_directions(self):
        s = summarize(_data())
        for cell in s["clocks"]["wall"].values():
            self.assertEqual((cell["optimized_faster"], cell["original_faster"], cell["ties"]),
                             (8, 8, 0))
            self.assertEqual(cell["median_pair_ratio"], 1.)
            for arm, expected, wins in (("original", 1.2, 8), ("optimized", .8, 0)):
                q = cell["by_first"][arm]
                self.assertEqual((q["pairs"], q["ratio"], q["median_pair_ratio"],
                                  q["optimized_faster"]), (8, expected, expected, wins))

    def test_cpu_decision_requires_both_cuts(self):
        for column, cut in ((2, "8"), (5, "release")):
            def scenario(i, j):
                if j != column:
                    return 150, 100
                if kind == "equal_bound":
                    # One loss per domain. The lower endpoint is exactly one.
                    return (50 if i < 4 else 150), 100
                # All four ties are in one fixed domain. The median remains > 1.
                return (100 if i % 4 == 0 or (kind == "eleven" and i == 1) else 150), 100
            for kind, wins in (("equal_bound", 12), ("eleven", 11), ("twelve", 12)):
                s = summarize(_data(scenario))
                cell = s["clocks"]["cpu"][cut]
                self.assertEqual(cell["optimized_faster"], wins)
                self.assertEqual(cell["ci975"][0], 1. if kind == "equal_bound" else 1.5)
                self.assertEqual(s["local_cpu_improvement"], kind == "twelve")
        s = summarize(_data(lambda i, j: (2, 1) if j in (2, 5) else (1, 1)))
        self.assertTrue(s["local_cpu_improvement"])
        self.assertEqual(s["clocks"]["cpu"]["prefill"]["ties"], 16)

    def test_no_partial_duplicate_reordered_or_changed_evidence(self):
        triples = _data()
        for bad in (triples[:-1], triples*2, triples[::-1], [triples[0]]*16,
                    [triples[0][1:], *triples[1:]]):
            with self.assertRaises(ValueError):
                summarize(bad)
        with self.assertRaisesRegex(ValueError, "duplicate prefix"):
            summarize(_data(repeat_prefix=True))
        p = triples[-1][2]
        p["order"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            summarize(triples)
        p["order"].reverse()
        p["optimized"]["cpu"][-1] += 1
        with self.assertRaisesRegex(ValueError, "receipt"):
            summarize(triples)

    def test_public_validation(self):
        s = summarize(_data())
        for path, value in (
            ("local_cpu_improvement", False), ("seed", 43), ("draws", 100),
            ("errors.between", 2.e-12), ("errors.byte_differences", 0),
            ("errors.history", "extra"), ("paths.original.hits", 4),
            ("clocks.cpu.8.ci975", [1., 0.]), ("clocks.cpu.release.ci95", [1., 2.]),
            ("clocks.wall.1.median_pair_ratio", float("inf")),
            ("clocks.cpu.1.original.p50_ms", 0.),
            ("clocks.wall.32.by_first.optimized.optimized_faster", True),
            ("clocks.cpu.33.optimized.total_ns", 1), ("clocks.cpu.prefill.ratio", 1.),
            ("clocks.wall.33.raw", []),
        ):
            bad = deepcopy(s)
            obj = bad
            *parts, last = path.split(".")
            for k in parts:
                obj = obj[k]
            obj[last] = value
            with self.subTest(field=path), self.assertRaises(ValueError):
                render(bad)
        self.assertIs(validate(s), s)
        bad = deepcopy(s)
        bad["paths"]["original"].update(nll=528., mean_nll=1.)
        with self.assertRaisesRegex(ValueError, "paired scores"):
            validate(bad)
