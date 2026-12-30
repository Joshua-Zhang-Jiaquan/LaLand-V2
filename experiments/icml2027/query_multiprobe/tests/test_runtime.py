"""Generated CPU prefixes only. The test oracle is allowed to scan every legal page."""

from dataclasses import astuple
from unittest import TestCase

from query_multiprobe import diagnostic, lookup, summary
from query_multiprobe.tests.oracle import brute


class Runtime(TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)
        cls.t = torch

    def test_four_frontiers_and_three_policies_against_exhaustive(self):
        t = self.t
        with t.inference_mode():
            rng = t.Generator(device="cpu").manual_seed(871)
            # The identity projection makes sign and weak-bit ties independently checkable.
            table = t.randint(-2, 3, (96, 48), generator=rng).float()
            planes = t.eye(48)
            for n in (64, 4096, 4128, 16352):
                ids = t.randint(0, 96, (n,), generator=rng)
                other = (ids[-8:] + 1) % 96
                actual = lookup.bounded(table, planes, ids, other, 96)
                original = diagnostic.reference(table, planes, ids, other, 96)
                summary.event(actual, original, 0)
                for point in summary.READS:
                    visible = ids[:-32] if point == "first" else ids
                    if point == "edited":
                        visible = t.cat((ids[:-8], other))
                    legal = n // 16 - (3 if point in ("first", "common") else 1)
                    means = table[visible].reshape(-1, 16, 48).mean(1)
                    keys = means / t.linalg.vector_norm(means, dim=-1, keepdim=True).clamp_min(1e-6)
                    query = keys[-1]
                    codes = [
                        [sum(1 << i for i, v in enumerate(bits) if v >= 0) for bits in page]
                        for page in keys[:legal].reshape(legal, 4, 12).tolist()
                    ]
                    margins = query.view(4, 12).tolist()
                    scores = (keys[:legal] * query).sum(-1).tolist()
                    for name, read in actual[point].items():
                        self.assertEqual(
                            astuple(read), brute(name, codes, margins, scores), (n, point, name)
                        )

    def test_frozen_projection_and_future_invariance(self):
        from architecture import archive

        t = self.t
        with t.inference_mode():
            rng = t.Generator(device="cpu").manual_seed(872)
            table = t.randn(96, 256, generator=rng)
            planes = archive.projections(256, 729, "cpu")
            ids = t.randint(0, 96, (16352,), generator=rng)
            other = (ids[-8:] + 35) % 96
            first = lookup.bounded(table, planes, ids, other, 96)
            reference = diagnostic.reference(table, planes, ids, other, 96)
            summary.event(first, reference, 128)
            changed = ids.clone()
            changed[-32:-16] = (changed[-32:-16] + 1) % 96
            second = lookup.bounded(table, planes, changed, other, 96)
            self.assertEqual(first["first"], second["first"])
            self.assertEqual(first["common"], second["common"])
            changed[-16:] = (changed[-16:] + 1) % 96
            third = lookup.bounded(table, planes, changed, other, 96)
            self.assertEqual(first["first"], third["first"])

    def test_zero_embeddings_and_recency_exclusion(self):
        t = self.t
        with t.inference_mode():
            ids = t.zeros(320, dtype=t.long)
            results = lookup.bounded(t.zeros((2, 48)), t.eye(48), ids, t.ones(8, dtype=t.long), 2)
            for point, arms in results.items():
                upper = 17 if point in ("first", "common") else 19
                for name, depth in (("exact", 16), ("singles", 4), ("cube", 2)):
                    self.assertEqual(arms[name].ranked, tuple(range(upper - depth, upper)))
                    self.assertEqual(arms[name].entries, 4 * depth)
