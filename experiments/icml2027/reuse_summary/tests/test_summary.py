"""Synthetic evidence only. No runtime or actual hardware artifacts."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from encoder_unit.tests.test_validate import sample
from encoder_unit import validate as enc
from refresh_unit.tests.test_validate import _fake
from refresh_unit import validate as dec

from reuse_summary import DESIGN, ENCODER, ODD, aggregate, canonical, render, verify
from reuse_summary.__main__ import read


def reports(cast=30.0, captured=20.0, refresh=5.0):
    even = [sample(i) for i in enc.RANKS]
    odd = [_fake(i) for i in ODD]
    values = dict(native=40.0, cast=cast, captured=captured, staged=1.0)
    for r in even:
        for window in r["windows"]:
            for k, obs in window["paths"].items():
                # Deliberately reverse the event advantage to test clock separation.
                obs.update(wall_ms=values[k], event_ms=60.0 - values[k])
        r["summary"] = enc.summary(r["windows"])
    for r in odd:
        for p in r["paired"]:
            p["graph"].update(wall_ms=10.0, event_ms=5.0)
            p["refresh"].update(wall_ms=refresh, event_ms=15.0)
        r["summary"] = dec.summary(r["paired"])
    return even, odd


def lookup(result, name):
    branch = "decoder" if name == "refresh_vs_graph" else "teacher"
    return result[branch]["comparisons"][name]


class SummaryTests(unittest.TestCase):
    def test_design_commitments(self):
        root = Path(__file__).resolve().parents[2]
        for folder, pin in (("reuse_device", DESIGN), ("encoder_unit", ENCODER),
                            ("refresh_unit", dec.DESIGN)):
            self.assertEqual(sha256((root / folder / "DESIGN.md").read_bytes()).hexdigest(), pin)

    def test_paired_window_totals(self):
        even, odd = reports()
        before = canonical([even, odd])
        result = aggregate(even, odd)
        self.assertEqual(canonical([even, odd]), before)
        self.assertEqual(result["decision"], dict(
            teacher="captured", decoder="refresh", integration_candidate=True))
        for name, rows in (("captured_vs_native", 32), ("refresh_vs_graph", 16)):
            comparison = lookup(result, name)
            self.assertTrue(comparison["passed"])
            self.assertEqual(comparison["faster_cards"], 4)
            self.assertEqual(len(comparison["cards"]), 4)
            all_rows = comparison["all"]
            self.assertEqual(all_rows["ratios"]["wall"], 2.0)
            self.assertLess(all_rows["ratios"]["event"], 1.0)
            self.assertEqual(all_rows["calls_per_path"], rows)
            self.assertEqual(all_rows["windows"], 16)
            self.assertEqual(all_rows["wins"], 16)
            for group in comparison["orders"].values():
                self.assertEqual(group["windows"], 8)
                self.assertEqual(group["calls_per_path"], rows // 2)
                self.assertEqual(group["wins"], 8)
        self.assertEqual(lookup(result, "captured_vs_native")["all"]["reference"]["wall_ns"],
                         640000000)
        self.assertIsNone(result["decoder"]["outside"]["verification"]["verification"]["wall_ns"])
        for d in result["teacher"]["diagnostics"].values():
            self.assertNotIn("passed", d)
        for private in (b'"rank"', b'"identity"', b'"uuid"', b'"teacher_sha256"', b'"targets"'):
            self.assertNotIn(private, canonical(result))
        even[0]["windows"][0]["order"].reverse()
        odd[-1]["paired"][1]["graph"]["wall_ms"] = 10**6
        self.assertIs(verify(result), result)

    def test_fallbacks_and_ties(self):
        for cast, capture, selected in (
            (30., 35., "cast"), (30., 30., "cast"), (30., 41., "cast"),
            (40., 35., "captured"), (40., 40., "native"), (55., 50., "native"),
        ):
            r = aggregate(*reports(cast=cast, captured=capture, refresh=10.0))
            self.assertEqual(r["decision"], dict(
                teacher=selected, decoder="graph", integration_candidate=selected != "native"))
            self.assertEqual(lookup(r, "refresh_vs_graph")["all"]["ties"], 16)
            if selected == "native":
                self.assertIn("without a speed claim", render(r))

    def test_failed_cast_does_not_block_capture(self):
        even, odd = reports(cast=50.0)
        for w in even[0]["windows"]:
            w["paths"]["cast"]["wall_ms"] = 10.0
        even[0]["summary"] = enc.summary(even[0]["windows"])
        r = aggregate(even, odd)
        self.assertFalse(lookup(r, "captured_vs_cast")["passed"])
        self.assertFalse(lookup(r, "cast_vs_native")["passed"])
        self.assertTrue(lookup(r, "captured_vs_native")["passed"])
        self.assertEqual(r["decision"]["teacher"], "captured")

    def test_one_card_vetoes_strong_pool(self):
        even, odd = reports()
        for p in odd[1]["paired"]:
            p["refresh"]["wall_ms"] = 11.0
        odd[1]["summary"] = dec.summary(odd[1]["paired"])
        c = lookup(aggregate(even, odd), "refresh_vs_graph")
        self.assertTrue(all(x["ratios"]["wall"] > 1 for x in c["orders"].values()))
        self.assertEqual(c["all"]["wins"], 12)
        self.assertEqual(c["all"]["losses"], 4)
        self.assertEqual(c["faster_cards"], 3)
        self.assertFalse(c["passed"])

    def test_relative_order_vetoes_four_card_sweep(self):
        even, odd = reports()
        for r in even:
            for w in r["windows"]:
                if w["order"].index("captured") > w["order"].index("native"):
                    w["paths"]["captured"]["wall_ms"] = 40.0
            r["summary"] = enc.summary(r["windows"])
        result = aggregate(even, odd)
        c = lookup(result, "captured_vs_native")
        self.assertEqual(c["faster_cards"], 4)
        self.assertEqual(c["orders"]["reference_first"]["ties"], 8)
        self.assertEqual(c["orders"]["candidate_first"]["wins"], 8)
        self.assertFalse(c["passed"])
        self.assertEqual(result["decision"]["teacher"], "cast")

    def test_sum_of_times_and_nanosecond_tie(self):
        even, odd = reports()
        for r in odd:
            for p, a, b in zip(r["paired"], (0.1, 0.1, 0.2, 0.2),
                               (0.2, 0.2, 0.1, 0.1), strict=True):
                p["graph"]["wall_ms"] = a
                p["refresh"]["wall_ms"] = b
            r["summary"] = dec.summary(r["paired"])
        c = lookup(aggregate(even, odd), "refresh_vs_graph")
        self.assertEqual(c["all"]["ratios"]["wall"], 1.0)
        self.assertEqual(c["faster_cards"], 0)
        self.assertEqual(c["all"]["wins"], 8)
        self.assertFalse(c["passed"])

    def test_original_validators_and_extra_boundaries(self):
        for mutation in (
            lambda a, b: a.reverse(), lambda a, b: b.reverse(),
            lambda a, b: b.pop(), lambda a, b: a.pop(),
            lambda a, b: a.__setitem__(0, sample(0, enc.CPU)),
            lambda a, b: b.__setitem__(0, _fake(1, dec.CPU)),
            lambda a, b: a[0]["identity"]["rows"].__setitem__(1, "e" * 64),
            lambda a, b: b[2]["checks"].update(exact_payloads=False),
            lambda a, b: a[1]["setup"]["fixture"].update(wall_ms=1_200_000.),
            lambda a, b: b[0]["setup"]["common"].update(peak_reserved_bytes=79 << 30),
            lambda a, b: a[2]["checks"].update(unknown=True),
        ):
            ab = reports()
            mutation(*ab)
            with self.assertRaises(ValueError):
                aggregate(*ab)

    def test_public_replay_and_external_commitment(self):
        valid = aggregate(*reports())
        for path, value in (
            (("decision", "teacher"), "native"),
            (("decision", "integration_candidate"), 1),
            (("teacher", "comparisons", "captured_vs_native", "passed"), False),
            (("teacher", "diagnostics", "staged_vs_cast", "passed"), True),
            (("decoder", "cards", 0, "windows", 2, "rows"), [False]),
            (("teacher", "cards", 1, "windows", 1, "order"), list(enc.PATHS)),
            (("decoder", "cards", 2, "verification", "verification", "wall_ns"), 3),
            (("teacher", "cards", 0, "windows", 2, "paths", "cast", "event_ms"), float("nan")),
            (("decoder", "cards", 0, "windows", 3, "paths", "graph", "wall_ns"), 1),
            (("teacher", "cards", 1, "setup", "captured", "peak_reserved_bytes"), 1),
            (("credit_hours",), 2), (("uuid",), "forbidden"),
        ):
            changed = deepcopy(valid)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(changed)
        raw = canonical(valid)
        for data, pinned in ((raw, True), (raw + b"\n\n", True), (raw + b"\n", False),
                             (json.dumps(valid, indent=2).encode() + b"\n", True),
                             (b'{"approved":false,' + raw[1:] + b"\n", True)):
            with patch.object(Path, "open", return_value=BytesIO(data)), self.assertRaises(ValueError):
                read("unused", sha256(data).hexdigest() if pinned else "0" * 64)
        data = raw + b"\n"
        with patch.object(Path, "open", return_value=BytesIO(data)):
            self.assertEqual(read("unused", sha256(data).hexdigest()), render(valid))
