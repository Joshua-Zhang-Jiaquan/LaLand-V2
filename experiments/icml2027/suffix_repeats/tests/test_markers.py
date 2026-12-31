import unittest
import numpy as np
from suffix_repeats.run import postings, labels, frozen, concentration, WIDTHS
from suffix_cache.engine import collect


class Spans(unittest.TestCase):
    def test_exact(self):
        ids = tuple(range(512))
        x = ids + ids[:7] + ids[17:34] + tuple(range(740, 972))
        marked = labels(x, postings(ids))
        self.assertEqual([17, 17, 0, 0, 0], marked.sum(1).tolist())
        self.assertFalse(marked[0, :7].any())
        self.assertTrue(marked[1, 7:24].all())
        whole = labels(ids + ids[-256:], postings(ids))
        self.assertTrue(whole.all())

    def test_complete_history(self):
        prefix = tuple(range(512))
        x = prefix + prefix[-7:] + tuple(range(248, 497))
        mark = labels(x, postings(prefix))
        self.assertFalse(mark[0, :7].any())
        self.assertFalse(mark[-1].any())

    def test_future(self):
        rng = np.random.default_rng(42)
        x = tuple(rng.integers(0, 4, size=4096).tolist())
        p = postings(x[:-256])
        first = frozen(x, p)
        self.assertEqual(collect(np.array(x))[0], first[0])
        self.assertEqual(first[:51], frozen(x[:-206] + (91,) * 206, p)[:51])
        self.assertTrue(all(s < 3840 for row in first for s, _, _ in row))
        self.assertTrue(all(0 < len(row) <= 4 for row in first))

    def test_oracle(self):
        rng = np.random.default_rng(42)
        x = tuple(rng.integers(0, 7, size=456).tolist())
        a = tuple(x[:290] + x[50:96] + x[336:])
        masks = labels(a, postings(a[:200]))
        for n, row in zip(WIDTHS, masks, strict=True):
            ref = set()
            for t in range(200, len(a) - n + 1):
                if a[t : t + n] in {a[s : s + n] for s in range(201 - n)}:
                    ref.update(range(t - 200, t - 200 + n))
            self.assertEqual(np.flatnonzero(row).tolist(), sorted(ref))

    def test_starts(self):
        # No successor at the split. The index must still return an earlier one.
        p = tuple([1, 2, 3, 4, 5] * 6 + [1, 2, 3, 4])
        w = frozen(p + tuple(range(256)), postings(p))
        self.assertEqual([29, 24, 19, 14], [s for s, _, _ in w[0]])

    def test_balanced(self):
        vals = np.ones(236)
        vals[:10] = 2
        x = concentration(vals)
        self.assertEqual(x["counts"], [49, 59, 59, 59])
        self.assertAlmostEqual(x["after_excluding_top_ten"], 1)
        self.assertAlmostEqual(x["share"], 20 / 246)


class DomainOrder(unittest.TestCase):
    def test_reconciliation(self):
        import json
        from suffix_repeats.run import reduce, tx

        x = np.repeat([1.0, 3.0, 2.0, 4.0], 59)
        base = tx.summarize(dict(gain=x))["gain"]
        y = json.loads(json.dumps(base, sort_keys=True))
        values = np.tile(x[:, None], (1, 256))
        mask = np.zeros((236, 5, 256), dtype=bool)
        reduce(values, values, mask, y)
        y["by_domain"]["english"] += 1
        with self.assertRaisesRegex(ValueError, "by_domain"):
            reduce(values, values, mask, y)
