"""Small, independent generated fixtures only. No PyTorch or campaign inputs."""

from math import log
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pair_access import MODES, V, features, fit, read
from pair_access.__main__ import capture, query
from pair_access.lookup import direct
from pair_access.stats import summarize


def p(x):
    return bytes([x]) * 16


class Access(TestCase):
    def test_recency_and_empty_lists(self):
        # The last complete page is always the query.
        self.assertEqual(direct(p(3) + p(4)), (0, -1))
        self.assertEqual(direct(p(1) * 3 + p(4)), (2, 1))
        self.assertEqual(direct(p(1) * 4), (2, 1))
        # Adjacent pairs outrank single token matches. Ties prefer the latest page.
        self.assertEqual(direct(bytes(range(16)) + p(15) + p(15) + bytes(range(16))), (0, 2))
        self.assertEqual(direct(p(4) + p(3) + p(9) + p(4)), (0, 2))

    def test_missing_disabled_and_duplicates(self):
        prefix = p(2) + p(3) + p(4) + p(5)
        mask = (True,) * 16 + (False,) * 16
        self.assertEqual(read(prefix, (1, -1), mask, enabled=True), (p(3), None))
        self.assertEqual(read(prefix, (-1, -1), (False,) * 32, enabled=False), (None, None))
        for pair, bits, switch in [
            ((0, -1), mask, False), ((1, -1), mask, 1), ((0, -1), tuple(map(int, mask)), True),
            ((0, -1), mask[:-1], True), ((0, -1), mask[::-1], True),
            ((0, 0), (True,) * 32, True), ((3, -1), mask, True),
            ((4, -1), mask, True), ((False, -1), mask, True), ((-2, -1), mask, True),
        ]:
            with self.assertRaises(ValueError):
                read(prefix, pair, bits, enabled=switch)
        for raw in (b"", bytes(48), p(V) * 4, list(prefix)):
            with self.assertRaises(ValueError):
                direct(raw)

    def test_misses_kept_and_expected_pages_absent_from_lookup(self):
        rows = tuple(p(i) + p(8) + p(9) + p(5) + p(31) * 2 for i in range(4))
        q = SimpleNamespace(order=(1, 3, 0, 2), rows=rows)

        def lookup(prefixes, *, audit):
            self.assertTrue(audit)
            self.assertEqual(prefixes, tuple(rows[i][:-32] for i in q.order))
            return tuple(((0, 1), (v[:16], v[16:32])) for v in prefixes)

        with patch("pair_access.__main__.checked", lookup):
            pages, hits = capture(q, (1, 2), True)
            self.assertEqual(hits, 0)
            self.assertEqual(pages, tuple((p(i), p(8)) for i in range(4)))


class Readout(TestCase):
    def test_independent_linear_kernel(self):
        # Inner products of active features reconstruct the complete gradient output.
        examples = [((bytes(range(16)), p(3)), 11), ((p(3), bytes(range(16))), 11),
                    ((p(3), p(3)), 7), ((p(1), p(3)), 45)]
        probe = p(3), bytes(reversed(range(16)))
        for mode in MODES:
            head = fit(mode, examples)
            independent = [0.] * V
            for (a, b), y in examples:
                strength = 0
                for i in range(16):
                    for j in (range(16) if mode.endswith("_shared") else [i]):
                        k = (j + (mode == "shift")) % 16
                        m = (i + (mode == "shift")) % 16
                        if mode.startswith("add"):
                            strength += sum(x == z for x in (a[i], b[i])
                                            for z in (probe[0][j], probe[1][j])) / 4
                        else:
                            strength += {a[i], b[m]} == {probe[0][j], probe[1][k]}
                for v in range(V):
                    independent[v] += 4 * strength * ((y == v) - 1/V) / len(examples)
            for observed, expected in zip(head(probe), independent, strict=True):
                self.assertAlmostEqual(observed, expected, places=11)
            if mode != "shift":
                self.assertEqual(head(probe), head(probe[::-1]))

    def test_no_answer_names_or_value_offset_in_features(self):
        def row(x, y):
            return (p(1)[:5] + bytes([x]) + p(2)[:10], p(4)[:5] + bytes([y]) + p(7)[:10])

        examples = [(row(x, y), 17 if x == y else 29) for x in (3, 6) for y in (3, 6)]
        heads = {name: fit(name, examples) for name in MODES}
        for pages, target in examples:
            for name, head in heads.items():
                logits = head(pages)
                if name.startswith("pair"):
                    self.assertEqual(logits.index(max(logits)), target)
                else:
                    self.assertEqual(logits[17], logits[29])
            for drop in ("first", "second", "both"):
                self.assertEqual(query(heads, "pair_drop_" + drop, pages), (0.,) * V)
            for drop in ("first", "second"):
                x = query(heads, "add_drop_" + drop, pages)
                self.assertEqual(x[17], x[29])
                self.assertGreater(x[17], x[0])

    def test_bad_features(self):
        for item in [(None,), (p(7), bytes(15)), (p(7), p(96)), (True, None)]:
            with self.assertRaises(ValueError):
                features("pair", item)
        for mode, examples in [("other", [((p(1), p(2)), 4)]), ("add", []),
                               ("pair", [((p(7), p(6)), False)])]:
            with self.assertRaises(ValueError):
                fit(mode, examples)


class Scores(TestCase):
    def test_name_changes_reconstruct_the_same_archive(self):
        question = [[float(y == i) for i in range(V)] for y in (91, 90, 90, 91)]
        result = summarize([[question] * 4], binding=True)
        self.assertEqual(result["complete"], 1)
        self.assertEqual(result["strict"], 16)
        self.assertEqual((result["fixed_question"], result["fixed_archive"]), (4, 4))
        self.assertEqual(result["name_changes"], {
            "single": dict(edges=16, changed=16, both_correct=16),
            "double": dict(edges=8, changed=0, both_correct=8),
        })
        for z in question:
            z[1] = 2.
        result = summarize([[question]], binding=False)
        self.assertEqual((result["complete_strict"], result["correct"]), (1, 0))

    def test_uniform_uses_all_ids(self):
        result = summarize([[[[0.] * V] * 4]], binding=False)
        self.assertEqual((result["strict"], result["correct"]), (0, 0))
        self.assertAlmostEqual(result["nll"], log(V))
        for malformed in ([], [[[]]], [[[[float("nan")] * V] * 4]], [[[[False] * V] * 4]]):
            with self.assertRaises(ValueError):
                summarize(malformed, binding=False)
