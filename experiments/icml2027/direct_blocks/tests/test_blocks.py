"""Resume and alignment checks on generated aggregate ledgers only."""

from copy import deepcopy
import unittest

from direct_match.decisions import Choice
from direct_blocks import packet


class Fake:
    def __init__(self):
        self.error = 0.0

    def __call__(self, n, i):
        del n, i
        return [[32.0] * 8, [31.0] * 8, [35.0] * 8]


class TestLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        off = Choice(False, False, False, 0, False)
        yes = Choice(False, True, True, 5, False)
        cls.flags = {n: [[off] * 8 for _ in range(256)] for n in packet.WIDTHS}
        for k in (0, 1, 9, 255):
            cls.flags[4096][k][k % 8] = yes
        cls.flags[16384][9][1] = yes
        cls.a = {
            str(n): [dict(native_nll=256.0, mixed_nll=248.0, suffix=str(i)) for i in range(256)]
            for n in packet.WIDTHS
        }
        cls.b = {
            str(n): [dict(native_nll=255.0, mixed_nll=280.0, suffix=str(i)) for i in range(256)]
            for n in packet.WIDTHS
        }
        cls.params = cls.a, cls.b, cls.flags
        cls.rows = [packet.measure(*cls.params, k, Fake()) for k in range(128)]

    def test_consumption(self):
        replay = packet.Stored(*self.params, self.rows)
        self.assertEqual(replay.batches, 4)
        self.assertEqual(replay(4096, 1), Fake()(4096, 1))
        with self.assertRaises(ValueError):
            replay(4096, 1)
        with self.assertRaises(ValueError):
            replay.summary()
        for n, i in [(4096, 0), (4096, 9), (16384, 9), (4096, 255)]:
            replay(n, i)
        self.assertEqual(replay.summary()["document_totals_checked"], 48)

    def test_bad_replay(self):
        for field, v in (
            ("stamp", "a" * 64),
            ("unit", True),
            ("max_error", float("nan")),
            ("max_error", 1e-6),
            ("values", []),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                packet.check_unit(*self.params, 0, dict(self.rows[0], **{field: v}))
        with self.assertRaises(ValueError):
            packet.Stored(*self.params, self.rows[:-1])
        changed = deepcopy(self.rows[0])
        changed["values"][0][2][1][3] += 1.0
        with self.assertRaises(ValueError):
            packet.check_unit(*self.params, 0, changed)
        swapped = deepcopy(self.rows[0])
        swapped["values"].reverse()
        with self.assertRaises(ValueError):
            packet.check_unit(*self.params, 0, swapped)

    def test_mixed_sets(self):
        self.assertEqual(packet.slots(self.flags, 4), [(4096, 9), (16384, 9)])
        self.assertEqual(packet.slots(self.flags, 1), [])
        self.assertEqual(packet.slots(self.flags, 127), [(4096, 255)])
        for k in (-1, 128, False):
            with self.assertRaises(ValueError):
                packet.slots(self.flags, k)

    def test_bounds(self):
        p = {
            str(n): dict(
                accepted_blocks=0,
                full=dict(contrasts=dict(joint_minus_lexical_neural=dict(estimate=0.0))),
            )
            for n in packet.WIDTHS
        }
        result = packet.inventory(self.flags, p)
        self.assertEqual(result["4096"]["paired_batches"], 3)
        self.assertEqual(result["4096"]["mixed_documents"], 4)
        self.assertAlmostEqual(
            result["16384"]["upper_penalty"]["singleton"], 0.000042306346469723, places=14
        )
        p["4096"]["accepted_blocks"] = 1
        with self.assertRaises(ValueError):
            packet.inventory(self.flags, p)
