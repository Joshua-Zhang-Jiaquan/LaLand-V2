"""Generated scores and bucket memberships. Only the standard library is needed."""

from hashlib import sha256
from unittest import TestCase
from unittest.mock import Mock

from query_coverage import diagnostic, grade, search


def routed(n, matches=(), scores=None):
    tables = [[int(i in row) for i in range(n)] for row in (*matches, (), (), (), ())[:4]]
    return search.rank([0] * n if scores is None else scores, tables, [1] * 4)


class Search(TestCase):
    def test_table_is_part_of_bucket_and_fallback_fills_only_empty_slots(self):
        rows = [[code] * 9 for code in (4, 1, 2, 3)]
        result = search.rank([0] * 9, rows, [1, 2, 3, 4])
        self.assertFalse(result.collisions)
        self.assertEqual(result.ranked, (7, 8))
        self.assertEqual(routed(9, ({3},)).ranked, (3, 8))
        self.assertEqual(routed(9, ({8},)).ranked, (7, 8))
        self.assertEqual(routed(9, ({1, 3},)).ranked, (1, 3))
        self.assertEqual(routed(1).native()["selected"], (0, -1))

    def test_cap_then_dedup_then_rank(self):
        result = routed(71, (range(20), {2, 3, 4}, {3, 4}, range(21, 37)))
        self.assertEqual(result.posted, frozenset((*range(2, 20), *range(21, 37))))
        self.assertIn(0, result.collisions)
        self.assertNotIn(0, result.posted)
        native = result.native()
        self.assertEqual(native["candidates"], (-1,) * 30 + tuple(sorted(result.posted)))
        self.assertEqual(native["shortlist"], tuple(range(2, 18)))
        self.assertEqual(native["regions"], (0, 1, 2, -1))
        self.assertEqual(native["selected"], (2, 3))

    def test_disjoint_and_shared_buckets(self):
        choices = tuple(range(offset, offset + 16) for offset in (0, 16, 32, 48))
        result = routed(65, choices, list(range(65)))
        self.assertEqual(len(result.posted), 64)
        self.assertEqual(result.ranked[:2], (63, 62))
        self.assertEqual(result.exhaustive[:2], (64, 63))
        self.assertEqual(routed(65, (range(65),) * 4).ranked, tuple(range(49, 65)))

    def test_malformed_search(self):
        for scores, rows in (
            ([float("nan")], [[0]] * 4),
            ([0], [[4096]] * 4),
            ([0], [[0]] * 3),
            ([0], [[0, 0]] * 4),
        ):
            with self.assertRaises(ValueError):
                search.rank(scores, rows, [1] * 4)


class Counts(TestCase):
    def test_stage_partition(self):
        n = 67
        hits = [
            grade._hits(r, 0)
            for r in (
                routed(n),
                routed(n, (range(17),)),
                routed(n, (range(1, 17), {0}), list(range(n))),
                routed(n, ({0, 1, 2},), [1, 2, 3] + [0] * (n - 3)),
                routed(n, ({0, 1},), list(range(n))),
            )
        ]
        cells = grade._cross(hits)
        self.assertEqual([sum(cells[k].values()) for k in grade.STAGES], [1] * 5)
        self.assertEqual(cells["projection_miss"]["1-2"], 1)
        self.assertEqual(cells["posting_cap"]["1-2"], 1)
        self.assertEqual(cells["shortlist_cut"]["65+"], 1)
        self.assertEqual(cells["top_two_cut"]["3-16"], 1)
        self.assertEqual(cells["selected"]["65+"], 1)
        self.assertTrue(grade._hits(routed(17), 16)["fallback"])

    def test_additional_pages_and_edit(self):
        early = routed(17, ({0},))
        later = routed(19, ({0},), [0] * 17 + [1, 1])
        edited = routed(19)
        event = grade.event((early, later, edited), 0)
        self.assertTrue(event["common"]["full_top2"])
        self.assertFalse(event["next"]["full_top2"])
        self.assertTrue(event["next"]["selected"])
        self.assertFalse(event["edited"]["selected"])
        events = {k: [event] * 20 for k in grade.LANGUAGES}
        gpu = {k: dict.fromkeys(grade.FIELDS, 0) for k in grade.LANGUAGES}
        result, prior = grade.summarize(events, gpu)
        self.assertFalse(result["published_domain_counts_match"])
        self.assertEqual(prior["overall"]["routes"]["selected"]["next_changed_by_edit"], 40)
        self.assertEqual(result["domains"]["chinese"]["queries"], 20)
        all_rows = result["overall"]
        self.assertEqual(all_rows["next_common_to_all"]["full_top2"]["losses"], 40)
        self.assertEqual(all_rows["next_to_edited"]["selected"]["losses"], 40)
        self.assertEqual(all_rows["first_to_next"]["selected"]["both"], 40)
        self.assertEqual(all_rows["native_to_full_top2"]["next"]["losses"], 40)
        self.assertEqual(all_rows["first_reference"]["selected"]["cpu_minus_gpu_first"], 40)
        events["english"] = events["english"][:-1]
        with self.assertRaises(ValueError):
            grade.summarize(events, gpu)

    def test_position_used_only_in_grading(self):
        routes = (routed(17, ({0},)), routed(19, ({8},)), routed(19))
        self.assertTrue(grade.event(routes, 0)["first"]["selected"])
        self.assertFalse(grade.event(routes, 128)["first"]["selected"])
        for pos in (-128, 1, 384, True):
            with self.assertRaises(ValueError):
                grade.event(routes, pos)

    def test_verify_prior(self):
        prior = dict(example=2)
        raw = diagnostic._encode(prior)
        digest = sha256(raw).hexdigest()
        path = Mock()
        path.is_symlink.return_value = False
        path.stat.return_value.st_size = len(raw)
        path.read_bytes.return_value = raw
        self.assertEqual(diagnostic.verify_prior(prior, path, digest), digest)
        for document, pin in ((prior, "0" * 64), (dict(example=3), digest), (prior, None)):
            with self.assertRaises(ValueError):
                diagnostic.verify_prior(document, path, pin)
