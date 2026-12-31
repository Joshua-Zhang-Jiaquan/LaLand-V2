import unittest
import torch
from adaptive_postings.lookup import _gate
from adaptive_postings.unigram.training import decide as previous
from anchored_postings import gate, picks, decide


def reference(q, a, novel):
    scores = []
    for end in range(4, 13):
        match = 0
        while match < end and q[-1 - match] == a[end - 1 - match]:
            match += 1
        scores.append((match, end))
    scores.sort(reverse=True)
    length, end = scores[0]
    prefer = []
    if length >= 4 and length > scores[1][0]:
        prefer = [i for i in range(end, 15) if novel[i]]
    rest = [i for i in reversed(range(15)) if novel[i] and i not in prefer]
    return (prefer + rest + [-1] * 8)[:8]


class TestIndex(unittest.TestCase):
    def test_reference_changes_only_probes(self):
        g = torch.Generator().manual_seed(42)
        q = torch.randint(0, 19, (3, 37, 16), generator=g)
        pair = torch.randint(0, 19, (3, 37, 2, 16), generator=g)
        pair[:, ::2, 0, :6] = q[:, ::2, -6:]
        pair[:, 1::4, 0, :4] = q[:, 1::4, -4:]
        pair[:, 1::4, 0, 8:12] = q[:, 1::4, -4:]
        direct = torch.randint(1, 20, (3, 37, 2), generator=g)
        x = gate(q, pair, direct)
        y = _gate(q, pair, direct)
        for i in (0, 3, 4, 5, 6):
            self.assertTrue(torch.equal(x[i], y[i]))
        self.assertEqual(x[1].shape, y[1].shape)
        self.assertTrue(torch.equal((x[2] >= 0).sum(-1), (y[2] >= 0).sum(-1)))
        novel = torch.rand((3, 37, 15), generator=g) > 0.2
        novel[0, 0, :] = False
        z = picks(q, pair[..., 0, :], novel)
        for i in range(3):
            for j in range(37):
                self.assertEqual(
                    z[i, j].tolist(),
                    reference(
                        q[i, j].tolist(), pair[i, j, 0].tolist(), novel[i, j].tolist()
                    ),
                )

    def test_early_and_late(self):
        suffix = torch.arange(40, 56, dtype=torch.long).view(1, 1, 16)
        for p in range(9):
            anchor = torch.arange(1, 17).view_as(suffix)
            anchor[..., p : p + 4] = suffix[..., -4:]
            positions = picks(suffix, anchor, torch.ones(1, 1, 15, dtype=torch.bool))
            self.assertEqual(positions[0, 0, 0].item(), p + 4)
            self.assertEqual(len(set(positions[0, 0].tolist())), 8)

    def test_no_future_or_budget_expansion(self):
        g = torch.Generator().manual_seed(42)
        x = torch.randint(100, 200000, (2, 100, 16), generator=g, dtype=torch.int32)
        x[:, 1, :4] = x[:, 89, -4:]
        x[:, 44, :4] = x[:, 1, 4:8]
        cuts = torch.tensor([90])
        v = decide(x, cuts)
        old = previous(x, cuts)
        self.assertTrue(torch.equal(v[0], old[0]))
        self.assertTrue(torch.equal(v[1], old[1]))
        self.assertEqual(v[2].shape, old[2].shape)
        self.assertEqual(v[2][0, 0].tolist(), [1, 44])
        x[:, 90:] = x[:, 1:2]
        self.assertTrue(torch.equal(v[2], decide(x, cuts)[2]))
