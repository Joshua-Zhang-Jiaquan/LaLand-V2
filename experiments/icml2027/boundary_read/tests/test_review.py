"""Independent replay checks on generated prefixes and fabricated scores only."""

import unittest

import torch

from architecture import archive
from boundary_read import review, routes, summary
from query_multiprobe import lookup


class Review(unittest.TestCase):
    @torch.inference_mode()
    def test_match_direct_membership(self):
        gen = torch.Generator().manual_seed(5555)
        planes = archive.projections(64, 11, "cpu")
        for size in (1, 853):
            table = torch.randn(size, 64, generator=gen)
            prompt = torch.randint(size, (16352,), generator=gen)
            first, _, _, _ = lookup._first(table, planes, prompt[:-32])
            pairs = routes.rank(table, planes, prompt, first["exact"].ranked[:2])
            self.assertEqual(pairs, review.independent_routes(table, planes, prompt))

    def test_paired_intervals(self):
        rows = []
        for i in range(40):
            item = dict(language=("english", "chinese")[i // 20])
            for history in ("intact", "removed"):
                item[history] = {
                    arm: dict(
                        nll=float((i + j) ** 2 % 23) / 9,
                        first=0,
                        exact=0,
                        hit=int(arm == "evidence"),
                    )
                    for j, arm in enumerate(routes.ARMS)
                }
            rows.append(item)
        stats = summary.summarize(rows)
        self.assertTrue(review.paired_check(rows, stats))
        stats["primary"]["full_minus_native"]["ci95"][0] += 1e-6
        with self.assertRaises(ValueError):
            review.paired_check(rows, stats)

    def test_incorrect_strings_still_count(self):
        packet = {
            h: {a: dict(ids=[1, 2, 3, 4], pair=[1, 2]) for a in routes.ARMS}
            for h in ("intact", "removed")
        }
        packet["intact"]["full"] = dict(ids=[1, 2, 4, 4], pair=[1, 5])
        packet["removed"]["full"] = dict(ids=[8, 2, 3, 4], pair=[1, 5])
        effects = review.changes([packet])["full_minus_native"]
        self.assertEqual(effects["intact"], dict(pair=1, first_id=0, string=1))
        self.assertEqual(effects["removed"], dict(pair=1, first_id=1, string=1))

    def test_require_both_languages_and_common_pool_counts(self):
        arms = {
            a: dict(
                intact=dict(nll=5.0, hit=int(a == "full"), first=0, exact=0), removed=dict(exact=0)
            )
            for a in routes.ARMS
        }
        domains = {
            language: dict(first=0, hit=0, exact=0, removed=0, mean_nll=5.0001)
            for language in summary.LANGUAGES
        }
        gpu = dict(intervals=[dict(development=dict(domains=domains))])
        reads = {
            p: {
                a: dict(hits=dict(selected=int(a == "full" and p == "common")))
                for a in routes.LIVE[1:]
            }
            for p in ("common", "first")
        }
        prev = dict(domains={k: dict(reads=reads) for k in domains})
        current = dict(languages={k: dict(arms=arms) for k in domains})
        self.assertAlmostEqual(review.compare(current, gpu, prev)["english"]["nll_change"], -0.0001)
        reads["common"]["full"]["hits"]["selected"] += 1
        with self.assertRaises(ValueError):
            review.compare(current, gpu, prev)
