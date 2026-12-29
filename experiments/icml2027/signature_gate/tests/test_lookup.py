"""Artificial features, counters and malformed handoffs only. No training records needed."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from signature_gate import packets, trial, summary
from signature_gate.core import Model, Cutoff, Scores, HALF, calibrate, complete, vector, count


def key(n):
    return vector([n] * 15 + [n % 2])


def example():
    # Same signature repeated on one packed row, including one negative.
    rows = [(key(0), True, 1), (key(1), False, 2), (key(0), True, 3), (key(0), False, 1)]
    records = count(rows)
    return records, Model([0, 2] + [0] * 15, records)


class TestScores(unittest.TestCase):
    def test_feature_and_eligibility(self):
        self.assertEqual(vector([16] * 15 + [1]), bytes([16] * 15 + [1]))
        self.assertTrue(complete([0, 248069, 4, 1]))
        self.assertFalse(complete([-1, 3, 4, 2]))
        for bad in ([17] * 16, [1] * 15, [0] * 15 + [2], [True] * 16):
            with self.assertRaises(ValueError):
                vector(bad)
        for bad in ([1, 2], [-2, 1, 2, 3], [248070, 0, 0, 0]):
            with self.assertRaises(ValueError):
                complete(bad)

    def test_distinct_support_and_unseen(self):
        records, m = example()
        self.assertEqual(records, [[key(0).hex(), 2, 3, 2], [key(1).hex(), 0, 1, 1]])
        self.assertEqual(m.score(key(0), True), Scores(0, Fraction(3, 5), 2))
        self.assertEqual(m.score(key(1), True), Scores(2, Fraction(1, 3), 1))
        self.assertEqual(m.score(key(2), True), Scores(4, HALF, 0))
        self.assertIsNone(m.score(key(2), False))
        gate = Cutoff(0, HALF)
        self.assertEqual(gate.choose(m.score(key(2), True)), (True, False))
        self.assertEqual(gate.choose(m.score(key(0), True)), (False, True))
        self.assertEqual(gate.choose(None), (False, False))

    def test_dictionary_integrity(self):
        records, m = example()
        for bad in (
            [],
            records[::-1],
            records + records,
            [[key(1).hex(), -1, 3, 2]],
            [[key(1).hex(), 2, 17, 1]],
            [[key(1).hex(), 2, 1, 1]],
            [[key(0).hex(), 0, 0, 0]],
        ):
            with self.assertRaises(ValueError):
                Model(list(m.weights), bad)
        for bad in ([], [(key(0), 1, 1)], [(key(0), True, 4096)]):
            with self.assertRaises(ValueError):
                count(bad)

    def test_threshold_repetition_and_cross_length(self):
        low = Scores(-2, Fraction(1, 4), 1)
        high = Scores(3, Fraction(7, 8), 8)
        tied = Scores(1, Fraction(2, 3), 2)
        rows = [[None] * 16 for _ in range(3072)]
        rows[0] = [high] * 16
        rows[1][8] = high
        rows[2][2] = tied
        rows[3][13] = tied
        rows[4][1] = low
        gate, stats = calibrate(rows)
        self.assertEqual(gate, Cutoff(1, Fraction(2, 3)))
        self.assertEqual(gate, Cutoff.load(gate.save()))
        self.assertEqual(stats["lookup"], dict(eligible=5, above=2, tied=2, above_neutral=True))
        self.assertEqual(gate.choose(tied), (False, False))
        panel = summary.ordinary(rows, gate)
        self.assertEqual(panel["activated_union"]["both"], 2)
        self.assertEqual(panel["by_length"]["4096"]["activated_blocks"]["lookup"], 8)
        self.assertEqual(panel["by_length"]["16384"]["activated_blocks"]["affine"], 9)
        self.assertAlmostEqual(
            panel["by_length"]["16384"]["nll_ceiling_per_suffix_token"]["affine"],
            36 * 0.6931471805599453 / (3072 * 256),
        )

    def test_neutral_and_empty(self):
        low = Scores(-100, Fraction(1, 4), 1)
        with self.assertRaises(ValueError):
            calibrate([[None] * 16] * 3072)
        gate, _ = calibrate([[low] * 16] * 3072)
        self.assertEqual(gate, Cutoff(0, HALF))
        for record in (
            dict(affine=-1, lookup=[1, 2]),
            dict(affine=0, lookup=[2, 4]),
            dict(affine=0, lookup=[1, 3]),
            dict(affine=0, lookup=[3, 0]),
        ):
            with self.assertRaises(ValueError):
                Cutoff.load(record)
        with self.assertRaises(ValueError):
            gate.choose(Scores(30, Fraction(2, 3), 0))

    def test_wrong_exposure_and_unknown(self):
        a = Scores(1, HALF, 0)
        b = Scores(0, Fraction(2, 3), 1)
        rows = [[None] * 16 for _ in range(3072)]
        rows[0] = [a] * 8 + [b] * 8
        rows[1][2] = b
        rows[2][-1] = b
        out = summary.ordinary(rows, Cutoff(0, HALF))
        self.assertEqual(out["activated_union"]["lookup_only"], 2)
        self.assertEqual(out["meets_two_document_target"], dict(affine=True, lookup=False))
        self.assertEqual(out["by_length"]["4096"]["eligible_by_key"]["unseen"]["blocks"], 8)
        self.assertEqual(
            out["by_length"]["4096"]["eligible_by_key"]["unseen"]["activated"]["lookup"], 0
        )
        with self.assertRaises(ValueError):
            summary.ordinary(rows[:-1], Cutoff(0, HALF))


class TestAudit(unittest.TestCase):
    def test_manifest(self):
        packets.approved_inventory()
        with self.assertRaises(ValueError):
            packets.packet("development")
        with self.assertRaises(ValueError):
            next(packets.linked(None, "cal", None))

    def test_members(self):
        for field in packets.FIELDS:
            groups = {k: {name: {k} for name in packets.FIELDS} for k in ("fit", "cal", "out")}
            self.assertEqual(packets.overlap(groups)["shared"]["fit_vs_out"][field], 0)
            groups["cal"][field].add("out")
            with self.assertRaises(ValueError):
                packets.overlap(groups)

    def test_short_label_and_padding(self):
        self.assertTrue(summary.correct([1, 2, 3, 4], [1, 2, 3, -2]))
        self.assertFalse(summary.correct([1, 2, 3, 4], [1, 4, 3, -2]))
        for invalid in ([-2] * 4, [1, -2, 3, -2], [1, 2, 3, -1]):
            with self.assertRaises(ValueError):
                summary.correct([1, 2, 3, 4], invalid)

    def test_linked(self):
        answer = summary.Answer
        cases = (
            answer("span", True, key(1), Scores(2, Fraction(1, 2), 0), (True, False), True),
            answer("related", True, key(2), Scores(0, Fraction(2, 3), 1), (False, True), True),
            answer("math", True, key(3), Scores(3, Fraction(4, 5), 9), (True, True), False),
            answer("update", True, key(0), None, (False, False), True),
        )
        rows = [replace(c, first=j == 0) for _ in range(256) for c in cases for j in range(16)]
        report = summary.answers(rows)
        self.assertEqual(report["all"]["eligible_correct"], 8192)
        self.assertEqual(report["all"]["accepted_correct"]["affine_only"], 4096)
        self.assertEqual(report["all"]["accepted_wrong"]["both"], 4096)
        self.assertEqual(report["first_query"]["queries"], 1024)
        self.assertEqual(report["accepted_by_support"]["lookup"]["one"]["distinct_keys"], 1)
        self.assertEqual(report["by_task"]["math"]["eligible_correct"], 0)
        self.assertEqual(report["contrast_per_query"], 0.0)
        rows[1] = replace(rows[1], first=True)
        with self.assertRaises(ValueError):
            summary.answers(rows)

    def test_repeated_or_changed_fit(self):
        records, m = example()
        v = dict(
            source={},
            manifest={},
            totals=dict(linked=16384, plain=24576, linked_complete=3, plain_complete=1, positive=2),
            weights=list(m.weights),
            records=records,
            threshold=Cutoff(0, HALF).save(),
            calibration={k: dict(above=0, above_neutral=False) for k in ("affine", "lookup")},
        )
        with TemporaryDirectory() as d:
            base = Path(d).resolve()
            a, b = (base / s for s in ("a", "b"))
            for path in (a, b):
                path.write_text(json.dumps(v))
                path.chmod(0o600)
            pin = sha256(a.read_bytes()).hexdigest()
            args = (pin, None, {}, base / "data")
            self.assertEqual(trial.frozen(a, b, *args)[0], v)
            with self.assertRaises(ValueError):
                trial.frozen(a, a, *args)
            with self.assertRaises(ValueError):
                trial.frozen(a, b, "0" * 64, *args[1:])
            b.write_text("different")
            with self.assertRaises(ValueError):
                trial.frozen(a, b, *args)


class TestReference(unittest.TestCase):
    def test_replay(self):
        from signature_gate import core

        _, m = example()
        values = [key(0), key(1), key(2), key(1)] * 4
        scores = [m.score(k, True) for k in values]
        rows = [scores] * 3 + [[None] * 16] * 3069
        g, rank = core.calibrate(rows)
        self.assertEqual(rank, core.replay_ordinary(rows, values * 3072, m, g))
        self.assertEqual(rank["lookup"]["tied"], 3)
        self.assertEqual(rank["affine"]["tied"], 3)
        self.assertEqual(core.signs(key(2), scores[2], m, g), (0, -1))
        with self.assertRaises(ValueError):
            core.signs(key(0), replace(scores[0], lookup=Fraction(1, 5)), m, g)
        with self.assertRaises(ValueError):
            core.signs(key(0), replace(scores[0], support=1), m, g)
        with self.assertRaises(ValueError):
            core.replay_ordinary(rows, values * 3071, m, g)

    def test_label_total_has_no_calibration_queries(self):
        self.assertEqual(packets.label_total("fit"), 64253)
        self.assertEqual(packets.label_total("out"), 64302)
        with self.assertRaises(ValueError):
            packets.label_total("cal")
