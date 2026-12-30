"""Tiny synthetic CPU tests of the production route versus exhaustive shadow search."""

from unittest import TestCase
from unittest.mock import patch

from query_coverage import search


class Native(TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from architecture import archive

        torch.set_num_threads(1)
        cls.torch = torch
        cls.archive = archive

    def test_probe_geometry_and_commit_cut(self):
        t = self.torch
        with t.inference_mode():
            rng = t.Generator(device="cpu").manual_seed(42109)
            table = t.randn(96, 256, generator=rng)
            planes = self.archive.projections(256, 729, "cpu")
            for n in (64, 4096, 4128, 16352):
                ids = t.randint(0, 96, (n,), generator=rng)
                first, second, edited = search.routes(table, planes, ids, (ids[-8:] + 1) % 96, 96)
                self.assertEqual(len(first.exhaustive), n // 16 - 3)
                self.assertEqual(len(second.exhaustive), n // 16 - 1)
                self.assertEqual(len(edited.exhaustive), n // 16 - 1)
                self.assertTrue(all(0 <= i < n // 16 - 3 for i in first.ranked))
                self.assertTrue(all(0 <= i < n // 16 - 1 for i in second.ranked))

    def test_earlier_read_has_no_final_block_dependency(self):
        t = self.torch
        with t.inference_mode():
            table = t.eye(32)
            planes = self.archive.projections(32, 729, "cpu")
            ids = t.full((320,), 2, dtype=t.long)
            ids[:16] = ids[-48:-32] = 0
            ids[16:32] = ids[-16:] = 1
            other = t.full((8,), 3, dtype=t.long)
            a, b, _ = search.routes(table, planes, ids, other, 32)
            changed = ids.clone()
            changed[-32:] = 0
            c, d, _ = search.routes(table, planes, changed, other, 32)
            self.assertEqual(a, c)
            self.assertEqual((a.exhaustive[0], b.exhaustive[0], d.exhaustive[0]), (0, 1, 0))
            with patch("query_replay.replay._routes", return_value=({}, {}, {})):
                with self.assertRaisesRegex(ValueError, "disagree"):
                    search.routes(table, planes, ids, other, 32)

    def test_zero_means_and_ties(self):
        t = self.torch
        with t.inference_mode():
            table = t.zeros((12, 32))
            planes = self.archive.projections(32, 729, "cpu")
            prompt = t.zeros(512, dtype=t.long)
            a, b, _ = search.routes(table, planes, prompt, t.ones(8, dtype=t.long), 12)
            for x in (a, b):
                self.assertEqual(x.exhaustive, tuple(range(len(x.exhaustive))))
                self.assertEqual(x.ranked, x.exhaustive[-16:])
