"""Only synthetic shapes and clocks. No hardware, raw records or model imports."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from unittest import TestCase
from unittest.mock import patch

from decoder_unit import validate as du
from decoder_unit.tests.test_validate import fixture
from vocab_unit import validate as vu
from vocab_unit.tests.test_validate import sample

from unit_summary import aggregate, render, verify
from unit_summary.__main__ import read


def decoder(a=7, b=8):
    raw = fixture()
    for j, pair in enumerate(raw["paired"]):
        pair["eager"]["wall_ms_per_unit"] = 10.0
        pair["graph"]["wall_ms_per_unit"] = float(b if j % 2 else a)
    raw["summary"] = du.summary(raw["paired"])
    return raw


def vocab(a=9, b=9):
    raw = sample(False)
    for arm, elapsed in zip(vu.ARMS, (a, b), strict=True):
        record = raw["orders"][arm]
        record["native"]["wall_ns"] = 10000
        record["scratch"]["wall_ns"] = 1000 * elapsed
        record.update(faster=8 * int(elapsed < 10), slower=8 * int(elapsed > 10),
                      tied=8 * int(elapsed == 10))
        raw["orders"][arm] = vu.combine([record])
    raw["all"] = vu.combine(list(raw["orders"].values()))
    return raw


def reports():
    return [decoder() for _ in range(4)], [vocab() for _ in range(4)]


class Study(TestCase):
    def test_exact_totals_and_anonymity(self):
        d, v = reports()
        d[2] = decoder(5, 6)
        v[0] = vocab(6, 8)
        d[1]["setup"]["capture"]["wall_ms"] = 12.5
        before = deepcopy((d, v))
        out = aggregate(d, v)
        self.assertEqual((d, v), before)
        self.assertEqual(out, aggregate(d[::-1], v[::-1]))
        self.assertEqual(out, verify(json.loads(json.dumps(out, sort_keys=True))))
        self.assertEqual(out["decoder"]["all"]["calls_per_path"], 64)
        self.assertEqual(out["decoder"]["all"]["eager"]["wall_ns"], 640_000_000)
        self.assertEqual(out["decoder"]["all"]["graph"]["wall_ns"], 448_000_000)
        self.assertEqual(out["decoder"]["all"]["ratios"]["wall_ns"], 640 / 448)
        self.assertEqual(out["decoder"]["memory"]["total_capture_ns"], 132_500_000)
        self.assertEqual(out["decoder"]["all"]["faster"], 16)
        self.assertEqual(out["decoder"]["orders"]["graph"]["pairs"], 8)
        self.assertEqual(out["vocabulary"]["all"]["pairs"], 64)
        self.assertEqual(out["vocabulary"]["orders"]["native"]["faster"], 32)
        self.assertEqual(out["vocabulary"]["memory"]["board"], 11 << 30)
        self.assertEqual(out["vocabulary"]["wall_ratio_range"], [10/9, 10/9, 10/7])
        for domain in ("decoder", "vocabulary"):
            self.assertTrue(out[domain]["green"])
            self.assertEqual(len(out[domain]["cards"]), 4)
        for word in ('"paired"', '"rank"', '"preclip_norms"', '"wall_ms_per_unit"'):
            self.assertNotIn(word, json.dumps(out))
        v[1]["orders"].clear()
        verify(out)

    def test_every_device_and_both_orders(self):
        d, v = reports()
        d[0] = decoder(11, 12)
        v[1] = vocab(10, 10)
        out = aggregate(d, v)
        for branch in ("decoder", "vocabulary"):
            self.assertEqual(out[branch]["faster_cards"], 3)
            self.assertGreater(out[branch]["all"]["ratios"]["wall_ns"], 1)
            self.assertFalse(out[branch]["green"])
        out = aggregate([decoder(3, 12) for _ in range(4)], [vocab(7, 10) for _ in range(4)])
        for branch in ("decoder", "vocabulary"):
            self.assertEqual(out[branch]["faster_cards"], 4)
            self.assertFalse(out[branch]["green"])
        self.assertEqual(out["vocabulary"]["all"]["tied"], 32)

    def test_hardware_and_uncompressed_prerequisites(self):
        d, v = reports()
        for a, b in ((d[:-1], v), (d, v + [vocab()]), (tuple(d), v), (v, d)):
            with self.assertRaises(ValueError):
                aggregate(a, b)
        for path, value in (
            ((0, 0, "shape", "width"), 64),
            ((0, 1, "checks", "restored_second"), False),
            ((0, 2, "paired", 3, "order"), ["eager", "graph"]),
            ((0, 2, "paired", 0, "graph", "wall_ms_per_unit"), 20.0),
            ((0, 3, "mode"), du.CPU),
            ((1, 1), sample(True)),
            ((1, 2, "memory", "board"), 0),
            ((1, 3, "orders", "native", "tied"), 1),
            ((1, 1, "checks", "owned"), False),
        ):
            obj = list(reports())
            node = obj
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                aggregate(*obj)

    def test_public_recalculation(self):
        public = aggregate(*reports())
        for path, value in (
            (("decoder", "green"), False),
            (("vocabulary", "faster_cards"), 3),
            (("vocabulary", "cards", 0, "rank"), 3),
            (("decoder", "cards", 0, "capture_ns"), True),
            (("decoder", "cards", 1, "orders", "eager", "tied"), 2),
            (("decoder", "cards", 0, "orders", "graph", "graph", "event_ns"), 2),
            (("decoder", "cards", 0, "memory", "graph", "allocated"), 500),
            (("vocabulary", "cards", 1, "orders", "native", "scratch", "wall_ns"), 12000),
            (("vocabulary", "cards", 1, "memory", "current"), 10 << 30),
            (("decoder", "protocol", "shape", "parameters"), 1),
            (("approved",), True),
            (("private",), 1),
        ):
            altered = deepcopy(public)
            node = altered
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(altered)

    def test_external_pin_and_markdown(self):
        obj = aggregate(*reports())
        raw = json.dumps(obj, indent=2).encode()
        with patch("unit_summary.__main__.Path") as path:
            path.return_value.open.return_value = BytesIO(raw)
            text = read("summary.json", sha256(raw).hexdigest())
            self.assertEqual(render(obj), text)
            self.assertIn("Vocabulary backward", text)
            self.assertIn("4/4", text)
        duplicate = raw.replace(b'"generated": true', b'"generated": true, "generated": true', 1)
        for blob, pin in ((raw, "0" * 64), (duplicate, sha256(duplicate).hexdigest())):
            with patch("unit_summary.__main__.Path") as path, self.assertRaises(ValueError):
                path.return_value.open.return_value = BytesIO(blob)
                read("summary.json", pin)
