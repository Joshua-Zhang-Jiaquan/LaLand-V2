"""Check generated membership and the historical census without an index or model."""

import unittest

import numpy as np

from posting_check.fixtures import cases, oracle


class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {case.name: case for case in cases()}
        cls.observed = {name: oracle(case) for name, case in cls.rows.items()}

    def test_reproducible_eligible_shapes(self):
        second = list(cases())
        self.assertEqual(len(self.rows), len(second))
        self.assertLessEqual(len(second), 180)
        for name, repeat in zip(self.rows, second, strict=True):
            case = self.rows[name]
            self.assertEqual(case.name, repeat.name)
            self.assertEqual(case[2:], repeat[2:])
            self.assertEqual(case.prefix.dtype, np.int64)
            self.assertEqual(case.prefix.ndim, 1)
            self.assertLessEqual(len(case.prefix), 16384)
            self.assertFalse(case.prefix.flags.writeable)
            self.assertTrue(np.array_equal(case.prefix, repeat.prefix))
            self.assertTrue(all(type(x) is int for x in case[2:]))
            self.assertTrue(0 <= case.source < len(case.prefix) // 16 - 1)
            self.assertTrue(0 <= case.start <= 12 - case.length)

    def test_unique_alignment_and_four_continuation_slots(self):
        for case in self.rows.values():
            history = case.prefix.reshape(-1, 16).tolist()
            source, visible = history[case.source], history[-1]
            self.assertNotIn(0, visible)
            length = case.length
            alignments = [
                (i, j)
                for i in range(17 - length)
                for j in range(17 - length)
                if source[i : i + length] == visible[j : j + length]
            ]
            self.assertEqual(len(alignments), 1, case.name)
            ((i, j),) = alignments
            self.assertEqual(i, case.start)
            if i and j:
                self.assertNotEqual(source[i - 1], visible[j - 1])
            if j + length < 16:
                self.assertNotEqual(source[i + length], visible[j + length])
            self.assertEqual(source[i + length : i + length + 4], [244000, 244001, 244002, 244003])

    def test_offsets_orders_and_identity_controls(self):
        expected = {(k, i) for k in range(5, 13) for i in range(13 - k)}
        for kind, result in (
            ("clean", (True, True, True)),
            ("unrelated", (False, True, True)),
            ("repeat", (False, False, False)),
        ):
            cells = [c for c in self.rows.values() if c.name.startswith(kind + "-")]
            self.assertEqual({(c.length, c.start) for c in cells}, expected)
            self.assertEqual({c.source for c in cells}, {0, 2})
            for case in cells:
                r = self.observed[case.name]
                self.assertEqual((r["original"], r["bounded"], r["exact"]), result)
                self.assertEqual(r["buckets"], case.length - 1)
                self.assertEqual(r["posting_rows"], int(kind != "clean"))
                self.assertEqual(r["raw_pages"], r["posting_rows"])

    def test_visibility_repeated_pairs_and_boundary_pages(self):
        for name in (
            "periodic",
            "same-source-repeat",
            "same-source-unrelated",
            "across-pages",
            "shared-in-run",
        ):
            self.assertTrue(self.observed[name]["original"], name)
        self.assertEqual(self.observed["periodic"]["pairs"], 4)
        shared = self.observed["shared-in-run"]
        self.assertLess(shared["buckets"], shared["pairs"])
        for name in ("shared-first-repeated", "shared-second-repeated"):
            self.assertFalse(self.observed[name]["bounded"])
        for name in ("edge-128", "reverse-256", "reverse-512", "last-history"):
            self.assertTrue(self.observed[name]["bounded"])
            self.assertEqual(self.observed[name]["raw_pages"], 1)
        self.assertEqual(self.rows["last-history"].source, 1022)
        self.assertEqual(len(self.rows["last-history"].prefix), 16384)

    def test_deduplication_and_maximum_work(self):
        for name, rows, pages, accept in (
            ("one-page-many-hits", 2, 1, True),
            ("one-page-real-hit", 2, 1, False),
            ("eleven-pages", 11, 11, True),
            ("eleven-with-repeat", 11, 11, False),
        ):
            r = self.observed[name]
            self.assertEqual(
                (r["posting_rows"], r["raw_pages"], r["bounded"]), (rows, pages, accept)
            )

    def test_overflow_precedes_posting_reads(self):
        for source in (0, 2, 4):
            for kind in ("unrelated", "real"):
                r = self.observed[f"overflow-{kind}-{source}"]
                self.assertTrue(r["overflow"])
                self.assertEqual(r["posting_rows"], 0)
                self.assertEqual(r["raw_pages"], 0)
                self.assertFalse(r["bounded"])
                self.assertEqual(r["exact"], kind == "unrelated")

    def test_native_columns_and_census_invariants(self):
        for r in self.observed.values():
            for k in ("original", "bounded", "exact", "overflow"):
                self.assertIs(type(r[k]), bool)
            for k in ("pairs", "buckets", "posting_rows", "raw_pages"):
                self.assertIs(type(r[k]), int)
            self.assertTrue(4 <= r["pairs"] <= 11)
            self.assertTrue(0 <= r["raw_pages"] <= r["posting_rows"] <= r["buckets"] <= r["pairs"])
            self.assertTrue(r["original"] <= r["bounded"] <= r["exact"])
            if not r["overflow"]:
                self.assertEqual(r["bounded"], r["exact"])

    def test_exclude_visible_page_as_source_and_require_visible_key(self):
        case = self.rows["clean-5-0"]
        with self.assertRaises(ValueError):
            oracle(case._replace(source=len(case.prefix) // 16 - 1))
        damaged = case.prefix.copy()
        damaged[-16:] = 0
        with self.assertRaises(ValueError):
            oracle(case._replace(prefix=damaged))
