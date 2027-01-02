"""Synthetic lexical sets, exact tie cases and arithmetic limits."""

from fractions import Fraction
import unittest

import numpy as np

from prompt_route.select import Synopsis, scan


def tokens(ids, size=12_288):
    assert 0 < len(ids) <= size
    return np.resize(np.asarray(ids, dtype="<u4"), size)


def query(ids):
    return tokens(ids, 3840)


def pages(*heads):
    return tuple(tokens(ids) for ids in heads) + tuple(
        tokens([240000+j]) for j in range(len(heads), 23))


def drop(items, j):
    return items[:j] + (None,) + items[j+1:]


class SelectionTests(unittest.TestCase):
    def compare(self, items, prompt, mode="weighted"):
        hit = Synopsis(items).choose(prompt, mode)
        self.assertEqual(hit, scan(items, prompt, mode))
        if hit is not None:
            self.assertIs(type(hit), int)
            self.assertIsNotNone(items[hit])
        return hit

    def test_absence_zero_norms_ubiquitous_and_removal(self):
        items = tuple(tokens([42] if j == 22 else [42, j]) for j in range(23))
        self.assertIsNone(self.compare(items, query([42])))
        self.assertEqual(self.compare(items, query([42]), "flat"), 22)
        # d=22 has positive weight with the original 23-slot reference.
        removed = drop(items, 3)
        self.assertEqual(self.compare(removed, query([42])), 22)
        for mode in ("weighted", "flat"):
            self.assertIsNone(self.compare(items, query([248069]), mode))
            self.assertIsNone(self.compare(drop(items, 22), query([42]), mode))

    def test_distinct_votes_and_mode_difference(self):
        items = tuple(tokens(ids) for ids in (
            [[1], [2, 3]] + [[2, 3, 100+i] for i in range(21)]))
        prompt = query([1, 2, 3])
        repeated = np.full(3840, 2, dtype="<u4")
        repeated[:2] = [1, 3]
        for mode, expected in (("weighted", 0), ("flat", 1)):
            self.assertEqual(self.compare(items, prompt, mode), expected)
            self.assertEqual(self.compare(items, repeated, mode), expected)

    def test_identical_and_distinct_equal_ratios_and_later_winner(self):
        for mode in ("weighted", "flat"):
            self.assertIsNone(self.compare(pages([8, 9], [9, 8]), query([9]), mode))
            # Overlap and mass are (1,1) and (2,4) in common weight units.
            self.assertIsNone(self.compare(pages([1], [2, 3, 4, 5]), query([1, 2, 3]), mode))
            later = pages([1], [2, 3, 4, 5], [6, 7])
            self.assertEqual(self.compare(later, query([1, 2, 3, 6, 7]), mode), 2)
            self.assertIsNone(self.compare(later, query([1, 2, 3, 6]), mode))

    def test_integer_floor_sub_float_ulp_gap_and_wide_products(self):
        # A has weight 79*2**20 - 1 by the floor at degree 7. B weighs one
        # unit more. Both groups have 13 IDs. Page 0 sees 3A+B in the prompt
        # and 3A+B outside. Page 1 sees 2A+2B in the prompt and 4B outside.
        groups = {"A": [2]*6 + [7]*7, "B": [1] + [4]*12}
        members = [[] for _ in range(23)]
        visible = []
        word = 0
        for j, blocks in enumerate((("AAAB", "AAAB"), ("AABB", "BBBB"))):
            for i, block in enumerate(blocks):
                degrees = [1]*256 + [d for key in block for d in groups[key]]
                for d in degrees:
                    members[j].append(word)
                    if i == 0:
                        visible.append(word)
                    for other in range(2, d+1):
                        members[other].append(word)
                    word += 1
        for j in range(2, 23):
            members[j].extend(range(word, word+512))
            word += 512
        a = (4*79 + 256*22) * (1 << 20) - 3
        left, right = Fraction(a*a, 2*a), Fraction((a+1)**2, 2*a+4)
        self.assertGreater(a*a, 2**64)
        self.assertGreater(right, left)
        self.assertEqual(float(left), float(right))
        self.assertEqual(self.compare(pages(*members), query(visible)), 1)

    def test_extreme_distinct_page_and_prompt_sizes(self):
        # Maximum weighted normalizer and maximum numerator for one slot.
        items = pages(range(12_288), range(12_288, 24_576))
        synopsis = Synopsis(items)
        self.assertEqual(int(synopsis._weighted[0]), 12_288 * 22 * 2**20)
        self.assertEqual(int(synopsis._flat[0]), 12_288)
        for mode in ("weighted", "flat"):
            self.assertEqual(self.compare(items, query(range(3840)), mode), 0)
            self.assertIsNone(self.compare(items, query([0, 12_288]), mode))

    def test_random_permutations_preserve_slot_identity(self):
        rng = np.random.default_rng(218)
        original = tuple(rng.integers(35000, size=12_288, dtype="<u4") for _ in range(23))
        prompt = original[15][::3][:3840]
        perm = rng.permutation(23).tolist()
        for items in (original, drop(original, 0), drop(original, 22), drop(original, 15)):
            shuffled = tuple(None if items[j] is None else rng.permutation(items[j])
                             for j in perm)
            for mode in ("weighted", "flat"):
                answer = self.compare(items, prompt, mode)
                if items[15] is not None:
                    self.assertEqual(answer, 15)
                new = self.compare(shuffled, prompt[::-1], mode)
                self.assertEqual(None if new is None else perm[new], answer)

    def test_exact_mask_gather_and_payload_ownership(self):
        items = pages([0, 248069], [1])
        prompt = query([0, 248069, 4])
        prompt.setflags(write=False)
        items[1].setflags(write=False)
        synopsis = Synopsis(items)
        self.assertIs(type(synopsis.nbytes), int)
        self.assertEqual(synopsis.nbytes, 4*248070 + (8+2)*23)
        self.assertEqual(Synopsis(drop(items, 5)).nbytes, synopsis.nbytes)
        for array in (synopsis._masks, synopsis._flat, synopsis._weighted):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        items[0][:] = 1
        self.assertEqual(synopsis.choose(prompt), 0)
        self.assertIsNone(Synopsis(items).choose(prompt))

        accesses = []
        masks = synopsis._masks

        class Gather:
            def __getitem__(self, ids):
                accesses.extend(ids.tolist())
                return masks[ids]

        synopsis._masks = Gather()
        self.assertEqual(synopsis.choose(prompt), 0)
        self.assertEqual(sorted(accesses), [0, 4, 248069])

    def test_reject_malformed_tokens_pages_queries_and_modes(self):
        items, prompt = pages([0]), query([0])
        synopsis = Synopsis(items)
        for invalid in (list(items), items[:-1], items+(None,), drop(drop(items, 0), 22)):
            with self.assertRaises(ValueError):
                Synopsis(invalid)
            with self.assertRaises(ValueError):
                scan(invalid, prompt)
        for x in (items[0], prompt):
            high = x.copy()
            high[0] = 248070
            for invalid in (x[:-1], x[None, :], high, x.tolist(), np.ma.array(x),
                            x.astype(">u4"), x.astype("i4"), x.astype("u8")):
                if x is prompt:
                    with self.assertRaises(ValueError):
                        synopsis.choose(invalid)
                    with self.assertRaises(ValueError):
                        scan(items, invalid)
                else:
                    with self.assertRaises(ValueError):
                        Synopsis((invalid,) + items[1:])
                    with self.assertRaises(ValueError):
                        scan((invalid,) + items[1:], prompt)
        for mode in ("other", 0, None, ["flat"]):
            with self.assertRaises(ValueError):
                synopsis.choose(prompt, mode)
            with self.assertRaises(ValueError):
                scan(items, prompt, mode)
