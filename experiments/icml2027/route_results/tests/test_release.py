"""Public counts and independent commitments only."""

import unittest

from route_results import release


class Release(unittest.TestCase):
    def test_count_scoring_separately_from_generation(self):
        counts = release.check(release.load())
        self.assertEqual(counts["queries"], 752)
        self.assertEqual(counts["reveal_rounds"], 4 * 752)
        self.assertEqual(counts["extra_scoring_calls"], 1999 + 960 - 752)
        self.assertIs(counts["passed"], counts["mismatched_queries"] == 0)

    def test_recommit_is_insufficient(self):
        side = release.load()
        side["receipt"] = "a" * 64
        p = release.report
        parent = p.load(p.G)
        # Rehashing a changed execution cannot replace the independent receipt.
        merged = dict(parent, receipt=side["receipt"], execution=side["execution"])
        side["reviewed_sha256"] = p.sha(p.encode(merged))
        self.assertIs(release.direct.verify(side), release.PASSED)
        with self.assertRaises(ValueError):
            release.check(side)
