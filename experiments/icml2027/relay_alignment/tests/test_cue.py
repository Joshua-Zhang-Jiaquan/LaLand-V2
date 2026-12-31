"""Synthetic examples and a direct enumerator for the two-page cue."""

from random import Random
from unittest import TestCase

import torch

from relay_alignment.cue import relay


def reference(q, pages, valid):
    """Enumerate all admissible placements, longest lengths first."""
    a, b = pages
    veto = (False, q)
    if min(q + a + b) < 0 or not all(valid[0] + valid[1]):
        return veto
    if any(q[-4:] == b[j : j + 4] for j in range(13)):
        return veto
    for width in range(12, 3, -1):
        hits = [i for i in range(13 - width) if q[-width:] == a[i : i + width]]
        if hits:
            if len(hits) != 1:
                return veto
            start = hits[0] + width
            break
    else:
        return veto
    for width in range(16 - start, 3, -1):
        candidate = a[start : start + width]
        hits = [j for j in range(16 - width) if candidate == b[j : j + width]]
        if hits:
            if len(hits) != 1:
                return veto
            if set(zip(candidate, candidate[1:])) & set(zip(q, q[1:])):
                return veto
            return True, [-1] * (16 - width) + candidate
    return veto


def example(at=0, width=4, shared=4, target=0):
    q = list(range(2**18 - 16, 2**18))
    a = list(range(5000, 5016))
    b = list(range(8000, 8016))
    end = at + width
    a[at:end] = q[-width:]
    a[end : end + shared] = range(shared)
    b[target : target + shared] = range(shared)
    return q, [a, b], [[True] * 16, [True] * 16]


class TestCue(TestCase):
    def compare(self, records, shape=None):
        if shape is None:
            shape = (len(records),)
        expected = [reference(*row) for row in records]
        args = []
        for i, (tail, dtype) in enumerate(
            [((16,), torch.long), ((2, 16), torch.long), ((2, 16), torch.bool)]
        ):
            data = torch.tensor([row[i] for row in records], dtype=dtype).reshape(shape + tail)
            args.append(data.repeat_interleave(2, -1)[..., ::2])  # Noncontiguous views.
        before = [v.clone() for v in args]
        mask, virtual = relay(*args)
        self.assertEqual(mask.shape, shape)
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(virtual.shape, shape + (16,))
        self.assertEqual(virtual.dtype, torch.long)
        self.assertEqual(mask.reshape(-1).tolist(), [z[0] for z in expected])
        self.assertEqual(virtual.reshape(-1, 16).tolist(), [z[1] for z in expected])
        for old, new in zip(before, args, strict=True):
            self.assertTrue(torch.equal(old, new))
        return mask, virtual

    def test_positions_and_widths(self):
        records = [
            example(i, width, shared, target)
            for width in range(4, 13)
            for i in range(13 - width)
            for shared in range(4, 17 - width - i)
            for target in (0, (15 - shared) // 2, 15 - shared)
        ]
        self.assertTrue(self.compare(records)[0].all())
        for j in range(12):
            mask, virtual = self.compare([example(8, 4, 4, j)], ())
            self.assertTrue(mask)
            self.assertEqual(virtual.tolist(), [-1] * 12 + list(range(4)))

    def test_unique_longest_and_hash_collisions(self):
        anchor = example(7, 5, 4, 11)
        anchor[1][0][:4] = anchor[0][-4:]  # A shorter repeated suffix is allowed.
        linked = example(0, 4, 5, 8)
        linked[1][1][:4] = list(range(4))
        later = example()
        later[0][:2] = later[1][0][8:10]  # Pair immediately beyond the chosen run.
        collision = example()
        # The lexical pair hash collides for these two distinct ordered pairs.
        collision[0][:2] = [104729, 1000003 % (1 << 18)]
        collision[1][0][4:6] = collision[1][1][:2] = [0, 0]
        self.assertTrue(self.compare([anchor, linked, later, collision], (2, 2))[0].all())

    def test_veto_preserves_query(self):
        records = [example() for _ in range(12)]
        records[0][1][0][8:12] = records[0][0][-4:]  # Tied A locations.
        records[1][1][1][8:12] = list(range(4))  # Tied B locations.
        records[2][1][1][-4:] = records[2][0][-4:]  # Direct cue in B.
        records[3][0][:2] = [2, 3]  # Last pair of the candidate occurs in recent.
        records[4][1][0][4:9] = [999] + list(range(4))  # Cannot skip a token.
        records[5][1][1][:4] = [700] * 4
        records[5][1][1][-4:] = list(range(4))  # No following token in B.
        records[6][1][0][:4] = [900] * 4
        records[6][1][0][9:13] = records[6][0][-4:]  # Insufficient room in A.
        records[7][2][0][-1] = False
        records[8][2][1][-1] = False
        records[9][0][:] = [-1] * 16
        records[10][1][1][-1] = -1
        records[11][1][0][0] = 777  # Only three suffix positions match.
        self.assertFalse(self.compare(records, (2, 3, 2))[0].any())

    def test_repetition_and_empty_batch(self):
        self.compare([], (3, 0))
        rng = Random(617)
        records = []
        for _ in range(80):
            q, (a, b), valid = example()
            for row in (q, a, b):
                row[:] = [rng.randrange(5) for _ in range(16)]
            a[2:6] = q[-4:]
            b[4:9] = a[6:11]
            records.append((q, [a, b], valid))
        self.compare(records, (2, 2, 4, 5))

    def test_no_future_access_or_input_alias(self):
        q, (a, b), valid = example(0, 4, 12, 3)
        tape = torch.tensor(q + a + b + [0] * 16)
        args = tape[:16], tape[16:48].view(2, 16), torch.tensor(valid)
        old = tape.clone()
        first = relay(*args)
        self.assertTrue(first[0])
        self.assertTrue(torch.equal(tape, old))
        tape[48:] = torch.arange(16) + 1
        second = relay(*args)
        self.assertTrue(torch.equal(first[1], second[1]))
        second[1].fill_(-1)
        self.assertTrue(torch.equal(tape[:48], old[:48]))

    def test_contract(self):
        q = torch.zeros(2, 16, dtype=torch.long)
        pages = torch.zeros(2, 2, 16, dtype=torch.long)
        valid = torch.ones_like(pages, dtype=torch.bool)
        for args in ((q.int(), pages, valid), (q, pages[:1], valid), (q, pages, valid.long())):
            with self.assertRaises(ValueError):
                relay(*args)
