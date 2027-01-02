"""Generated page banks and a separate exhaustive set calculation."""

import unittest
import weakref

import numpy as np

from new_pairs.unique import Index


N, V = 12_288, 248_070


def repeat(values):
    return np.resize(np.asarray(values, dtype="<u4"), N)


def constant(m=23):
    return tuple(np.full(N, j, dtype="<u4") for j in range(m))


def check_oracle(test, pages):
    """Check all pairs in the observed alphabet and absent boundary examples."""
    voters, follows = {}, {}
    for j, page in enumerate(pages):
        words = page.tolist()
        for v in set(words):
            voters.setdefault(v, set()).add(j)
        for u, v in zip(words, words[1:]):
            follows.setdefault(u, set()).add(v)
    inside = [{v for v, js in voters.items() if js == {j}} for j in range(len(pages))]
    ids = set(voters) | {0, V-1, 177771}
    index = Index(pages)
    for u in ids:
        allowed = {v: j for j, group in enumerate(inside) for v in group - follows.get(u, set())}
        view = index.lookup(u)
        test.assertIs(type(view.sizes), tuple)
        test.assertIs(type(view.excluded), tuple)
        test.assertTrue(all(type(n) is int for n in view.sizes + view.excluded))
        test.assertEqual(view.sizes, tuple(map(len, inside)))
        test.assertEqual(view.excluded, tuple(len(g & follows.get(u, set())) for g in inside))
        for v in ids:
            actual = view.owner(v)
            test.assertEqual(actual, allowed.get(v))
            if actual is not None:
                test.assertIs(type(actual), int)


class UniqueTest(unittest.TestCase):
    def test_exhaustive_random_banks_and_duplicate_pairs(self):
        rng = np.random.default_rng(84)
        for m in (22, 23):
            bank = []
            for j in range(m):
                pool = np.array([0, V-1, j % 5, 100+j, 1000+j, 10000+j], dtype="<u4")
                page = pool[rng.integers(len(pool), size=N)]
                bank.append(page)
            # Vary order and multiplicity while preserving read-only inputs.
            bank[0] = repeat([0, 0, 1, 2000, 1, 2000, 1, 2000])[::-1]
            bank[0].setflags(write=False)
            check_oracle(self, tuple(bank))

    def test_all_shared_and_zero_as_token_and_owner(self):
        pages = (repeat([0, V-1]),) * 23
        idx = Index(pages)
        self.assertEqual(idx.nbytes, V + 46)
        self.assertEqual(idx.lookup(0).sizes, (0,)*23)
        self.assertIsNone(idx.lookup(V-1).owner(0))
        pages = constant(22)
        idx = Index(pages)
        self.assertEqual(idx.lookup(1).owner(0), 0)
        self.assertIsNone(idx.lookup(0).owner(0))
        self.assertEqual(idx.lookup(0).excluded, (1,) + (0,)*21)
        self.assertEqual(idx.nbytes, V + 44 + 22*8)

    def test_high_word_and_page_bits_and_no_join(self):
        pages = constant()
        pages[-2][-1] = 612
        pages[-1][0] = V-2
        pages[-1][1:] = V-1
        idx = Index(pages)
        self.assertEqual(idx.lookup(612).owner(V-2), 22)
        self.assertIsNone(idx.lookup(V-2).owner(V-1))
        self.assertIsNone(idx.lookup(V-1).owner(V-1))
        self.assertEqual(idx.lookup(V-1).owner(V-2), 22)
        self.assertEqual(idx.lookup(V-1).owner(0), 0)
        self.assertEqual(int(idx._pairs[-1]), ((V-1) << 23) | (23 << 18) | (V-1))
        check_oracle(self, pages)

    def test_permutation_and_recomputed_ownership_after_removal(self):
        pages = constant()
        pages[1][:3] = [888, 222, 221]
        pages[18][:3] = [888, 223, 222]
        old = Index(pages)
        self.assertIsNone(old.lookup(999).owner(222))
        cut = Index(pages[:1] + pages[2:])
        self.assertEqual(cut.lookup(999).owner(222), 17)
        self.assertIsNone(cut.lookup(223).owner(222))
        order = np.random.default_rng(75).permutation(23).tolist()
        new = Index(tuple(pages[j] for j in order))
        self.assertEqual(old.nbytes, new.nbytes)
        for u in (0, 222, 888, 999):
            a, b = old.lookup(u), new.lookup(u)
            self.assertEqual(b.sizes, tuple(a.sizes[j] for j in order))
            self.assertEqual(b.excluded, tuple(a.excluded[j] for j in order))
            for v in (*range(23), 888, 221, 222, 223, V-1):
                j = b.owner(v)
                self.assertEqual(a.owner(v), None if j is None else order[j])

    def test_payload_bound_all_successors_exclusive_every_pair_distinct(self):
        # Alternating a page-specific anchor and fresh IDs makes every
        # within-page pair different while keeping the vocabulary small.
        pages = constant()
        for j, page in enumerate(pages):
            base = j * (N//2+1)
            page[::2] = base
            page[1::2] = np.arange(base+1, base+1+N//2)
        idx = Index(pages)
        self.assertIs(type(idx.nbytes), int)
        self.assertEqual(idx.nbytes, 8*23*12287 + 248070 + 46)
        self.assertEqual(idx._owners.dtype, np.uint8)
        self.assertEqual(idx._sizes.dtype, np.uint16)
        self.assertEqual(idx._pairs.dtype, np.uint64)
        self.assertTrue(np.all(idx._pairs[1:] > idx._pairs[:-1]))
        view = idx.lookup(0)
        self.assertEqual(view.sizes, (6145,)*23)
        self.assertEqual(view.excluded, (6144,) + (0,)*22)
        self.assertEqual(view.owner(0), 0)
        self.assertIsNone(view.owner(6144))
        self.assertEqual(view.owner(6145), 1)

    def test_immutable_snapshot_and_independent_causal_views(self):
        pages = constant()
        refs = [weakref.ref(p) for p in pages]
        idx = Index(pages)
        view = idx.lookup(0)
        before = (view.sizes, view.excluded)
        pages[1][:] = 0
        del pages
        self.assertTrue(all(ref() is None for ref in refs))
        for a in (idx._pairs, idx._owners, idx._sizes):
            with self.assertRaises(ValueError):
                a.setflags(write=True)
        with self.assertRaises(AttributeError):
            view.excluded = ()
        self.assertIsNone(idx.lookup(1).owner(1))
        self.assertEqual(view.owner(1), 1)
        self.assertIsNone(view.owner(0))
        self.assertEqual(view.owner(1), 1)
        self.assertEqual((view.sizes, view.excluded), before)

    def test_reject_malformed_pages_and_ids(self):
        pages = constant()
        for bad in (list(pages), pages[:-2], pages + pages[:1]):
            with self.assertRaises(ValueError):
                Index(bad)
        page = pages[0]
        for bad in (None, page.tolist(), page[:-1], page[None], page.astype(">u4"),
                    np.ma.array(page), page.astype("i4"), page.astype("u8"), repeat([0, V])):
            with self.assertRaises(ValueError):
                Index((bad,) + pages[1:])
        idx = Index(pages)
        view = idx.lookup(0)
        for bad in (None, False, True, 1., "1", -1, V, 2**64, np.uint32(0), np.int64(1)):
            for call in (idx.lookup, view.owner):
                with self.assertRaises(ValueError):
                    call(bad)
