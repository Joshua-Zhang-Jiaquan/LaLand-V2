"""Generated sensors only. No training folder or accelerator is needed."""

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from card_activity import decompose, moments
from card_activity.report import extract, published, verify, w
from width_activity.tests.test_comparison import generated


def poll(values):
    return [(b, 200 + i) for i, b in enumerate(values)]


class Algebra(TestCase):
    def test_persistent_and_transient(self):
        a = poll([0, 100] * 4)
        b = poll([100, 0] * 4)
        for second, averages, dominant in (
            (a, [0, 100] * 4, "persistent_card"), (b, [50] * 8, "residual")
        ):
            raw = moments([[a, second]])
            d = decompose(raw["busy"], averages, 100)
            self.assertEqual(d["share"][dominant], 1)
            self.assertEqual(d["total_variance"], 2500)
            self.assertEqual(d["card_mean_range"], 100 if second == a else 0)
            self.assertEqual(decompose(raw["power"], range(200, 208), 2000)["share"]
                             ["persistent_card"], 1)

    def test_uneven_polls_strict_threshold_and_no_variation(self):
        a, b, c = (poll([x] * 8) for x in (40, 20, 80))
        raw = moments([[a], [b, c, b]])
        d = decompose(raw["busy"], [40] * 8, 100)
        self.assertEqual(d["share"]["common_time"], 1)
        self.assertEqual(d["total_variance"], 400)
        self.assertEqual(raw["all_below_50"], [5, 6])
        self.assertEqual(raw["low_polls"], 3)
        fixed = moments([[poll([50] * 8)]])
        self.assertEqual(fixed["low_polls"], 0)
        self.assertFalse(any(decompose(fixed["busy"], [50] * 8, 100)["share"].values()))
        self.assertEqual(moments([[poll([49] * 7 + [50])]])["low_polls"], 0)

    def test_independent_weighted_residual(self):
        groups = [
            [poll([((i * 29 + t * (i + u) + u) % 99) + 0.25 for i in range(8)])
             for t in range(n)] for u, n in enumerate([1, 4, 2])
        ]
        # Explicit weighted cells and both fitted means, independent of raw second moments.
        cells = [
            (Fraction(1, 24 * len(group)), (u, j), i, Fraction(b))
            for u, group in enumerate(groups) for j, row in enumerate(group)
            for i, (b, _) in enumerate(row)
        ]
        mean = sum(wt * x for wt, _, _, x in cells)
        cards = [8 * sum(wt * x for wt, _, i, x in cells if i == k) for k in range(8)]
        common = {(u, j): sum(Fraction(b) for b, _ in row) / 8
                  for u, group in enumerate(groups) for j, row in enumerate(group)}
        error = sum(wt * (x - cards[i] - common[t] + mean) ** 2 for wt, t, i, x in cells)
        result = decompose(moments(groups)["busy"], list(map(float, cards)), 100)
        self.assertEqual(result["variance"]["residual"], float(error))
        self.assertEqual(result["total_variance"], float(sum(wt * (x - mean)**2
                                                          for wt, _, _, x in cells)))
        self.assertAlmostEqual(sum(result["share"].values()), 1)

    def test_reject_partial_or_invalid_readings(self):
        for bad in ([], [[]], [[poll([50] * 7)]], [[poll([101] * 8)]],
                    [[poll([True] * 8)]], [[[(0, float("nan"))] * 8]]):
            with self.assertRaises(ValueError):
                moments(bad)


class Source(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        stage = w.WIDER[131072]
        receipt, out, ledger = generated(cls.root, stage)
        profile = out / "profile-131072.json"
        profile.write_text(json.dumps(json.loads(profile.read_bytes()), indent=2, sort_keys=True))
        receipt["sidecars"]["profile"] = sha256(profile.read_bytes()).hexdigest()
        cls.csv = ledger / "001/gpu.csv"
        cls.file = cls.root / "evidence/F2-131072.json"
        cls.file.parent.mkdir()
        cls.row = w._one(cls.root, "F2", stage, receipt)
        published._verify(cls.row, "F2", stage, receipt)
        cls.file.write_text(json.dumps({"wider": cls.row}))
        cls.pin = sha256(cls.file.read_bytes()).hexdigest()
        # Supply only the synthetic public profile and boundary to the two catalogs.
        for patch in (
            mock.patch.object(w, "HERE", cls.root),
            mock.patch.object(published, "report", return_value={
                (131072, "F2"): (cls.row, cls.file.name)
            }),
            mock.patch.object(w.public, "report", return_value={("F2", receipt["step"]): receipt}),
        ):
            patch.start()
            cls.addClassCleanup(patch.stop)
        cls.summary = extract(cls.root, "F2", 131072, expected=cls.pin)

    def test_replay_and_public_round_trip(self):
        data = json.loads(json.dumps(self.summary, allow_nan=False))
        self.assertEqual(verify(data, expected=self.pin), data)
        self.assertEqual(data["accepted_polls"], 396)
        self.assertEqual(data["busy_pct"]["card_mean_range"], 7)
        self.assertEqual(data["busy_pct"]["share"]["persistent_card"], 1)
        self.assertEqual(data["all_cards_below_50_fraction"], 1)
        for token in ("hidden", "170000", str(self.root), "per_card", "gpu.csv"):
            self.assertNotIn(token, json.dumps(data))

    def test_changed_digest_or_summary(self):
        for field, value in (
            ("source_sha256", "0" * 64), ("sensor_digest", "1" * 64),
            ("accepted_polls", 395), ("all_cards_below_50_fraction", False),
            ("updates", 98), ("other", "unrequested"),
        ):
            with self.assertRaises(ValueError):
                verify({**self.summary, field: value})
        bad = deepcopy(self.summary)
        bad["exact"]["busy"]["reading_square"] = [0, 1]
        with self.assertRaises(ValueError):
            verify(bad)
        with self.assertRaises(ValueError):
            verify(self.summary, expected="f" * 64)
        raw = self.file.read_bytes()
        self.addCleanup(self.file.write_bytes, raw)
        self.file.write_bytes(raw + b"\n")
        with self.assertRaises(ValueError):
            verify(self.summary)

    def test_coverage_missing_after_filter(self):
        with mock.patch.dict(self.row["coverage"], observed=98, missing=1):
            raw = self.file.read_bytes()
            self.addCleanup(self.file.write_bytes, raw)
            self.file.write_text(json.dumps({"wider": self.row}))
            with self.assertRaisesRegex(ValueError, "eligible updates"):
                extract(self.root, "F2", 131072)

    def test_changed_monitor_timestamp_with_same_busy(self):
        raw = self.csv.read_text()
        self.addCleanup(self.csv.write_text, raw)
        lines = raw.splitlines(keepends=True)
        k = 20 * 4 * 8 + 7
        self.assertIn(".007000,", lines[k])
        lines[k] = lines[k].replace(".007000,", ".008000,")
        self.csv.write_text("".join(lines))
        with self.assertRaises(ValueError):
            extract(self.root, "F2", 131072)
