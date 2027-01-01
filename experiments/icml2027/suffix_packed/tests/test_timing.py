"""Audit raw trials and decision thresholds without requiring a clock or a compiler."""

from copy import deepcopy
from fractions import Fraction
from unittest import TestCase
from pathlib import Path
import json

from suffix_packed import bench, delayed, table


class Trials(TestCase):
    def test_independent_clock_order(self):
        eager, late = table.packets()
        for packet, nwins in ((eager, 0), (late, 7)):
            case, n, ok = table.primary(packet)
            self.assertEqual((n, ok), (nwins, False))
            self.assertEqual((case["horizon"], case["stream"]), (524288, "doubled"))
            ratios = table.ratios(case, 3)
            native = [p[i % 2][3] for i, p in enumerate(case["pairs"])][1:]
            new = [p[1 - i % 2][3] for i, p in enumerate(case["pairs"])][1:]
            self.assertEqual(
                ratios, tuple(Fraction(a, b) for a, b in zip(new, native, strict=True))
            )
            self.assertEqual(sum(x["comparisons"] for x in packet["cases"]), 6352914)

    def test_excludes_warmup_and_requires_every_pair(self):
        packet = table.packets()[0]
        case = table.primary(packet)[0]
        original = table.ratios(case, 3)
        case["pairs"][0][0][3] = 1
        self.assertEqual(original, table.ratios(case, 3))
        for i, p in enumerate(case["pairs"]):
            if i:
                p[1 - i % 2][3] = p[i % 2][3] - 1
        self.assertEqual(table.primary(packet)[1:], (8, True))
        case["pairs"][8][1][3] += 1
        self.assertEqual(table.primary(packet)[1:], (7, False))

    def test_reject_changes_to_shapes_and_controls(self):
        packet = table.packets()[0]
        for k, v in (
            ("columns", packet["columns"][::-1]),
            ("threads", True),
            ("warmups", 0),
            ("source", {}),
            ("array_bytes_per_position", [28, 7]),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                bench.verify({**packet, k: v})
        for k, v in (
            ("pairs", []),
            ("active", 1),
            ("stream", "other"),
            ("fingerprint", "0"),
        ):
            altered = deepcopy(packet)
            altered["cases"][0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                bench.verify(altered)
        packet["cases"][-1]["pairs"][8][0][2] = True
        with self.assertRaises(ValueError):
            bench.verify(packet)

    def test_delayed_matches_the_exact_eager_observations(self):
        original = json.loads((bench.HERE / "delayed.json").read_bytes())
        for key in ("provenance", "timing"):
            changed = deepcopy(original)
            if key == "provenance":
                changed[key]["visits"]["delayed"][-1][2] -= 1
            else:
                c = next(q for q in changed[key]["cases"] if q["horizon"] == 262144)
                c["fingerprint"] = str(int(c["fingerprint"]) + 1)
            with self.assertRaises(ValueError):
                delayed.verify(changed)

    def test_published_report(self):
        self.assertEqual(
            (Path(table.__file__).parent / "TABLES.md").read_text(), table.table()
        )
