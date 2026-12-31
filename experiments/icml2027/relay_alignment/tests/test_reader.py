import unittest

import torch

from adaptive_postings.unigram import reader as adaptive
from cycle_four import model
from evaluation import linked
from one_index.tests.test_reader import tokens
from relay_alignment import MODES, reader, coverage


class TestRead(unittest.TestCase):
    def test_reverse(self):
        cue = torch.tensor([[[-1] * 12 + [1, 2, 3, 4]]])
        reverse = reader.reverse(cue)
        self.assertTrue(torch.equal(cue, reader.reverse(reverse)))
        self.assertEqual(reverse[0, 0].tolist(), [-1] * 12 + [4, 3, 2, 1])
        with self.assertRaises(ValueError):
            reader.reverse(cue.flip(-1))

    def test_checked_decision(self):
        fixture = tokens().view(1, 20, 16).int()
        q = torch.tensor([12])
        original = coverage.decide(fixture, q)
        pair, eligible, virtual, redirected = original
        self.assertEqual(pair[0, 0].tolist(), [2, 6])
        self.assertTrue(eligible.item() and redirected.item())
        self.assertEqual(virtual[0, 0].tolist(), [-1] * 8 + list(range(9, 17)))
        future = fixture.clone()
        future[:, 12:, :] = 0
        for a, b in zip(original, coverage.decide(future, q), strict=True):
            self.assertTrue(torch.equal(a, b))

    @torch.inference_mode()
    def test_interventions(self):
        for arm in ("F2", "F1"):
            torch.manual_seed(42)
            m = model.make(arm, "tiny").eval()
            view = adaptive.view(m)
            x = tokens()
            state = m.commit(x[:, :192])
            live, route = linked._read(view, state, 35, "learned")
            raw = live[2][5].recent.clone()
            proposed = reader.prepare(
                m, view, state, 35, [2, 6], [-1] * 8 + list(range(9, 17))
            )
            self.assertEqual(tuple(proposed), MODES)
            self.assertTrue(torch.equal(proposed["actual"][2][5].recent, raw))
            self.assertTrue(torch.equal(proposed["swapped"][2][5].recent, raw))
            self.assertEqual(proposed["both"][2][5].recent[0, 0, -1].item(), 16)
            y = x[0, 104:108]
            score = linked._score(view, live, 35, y, None)
            record = reader.score(m, proposed, 35, y, None, score)
            self.assertEqual(record["actual"], score)
            self.assertTrue(torch.equal(proposed["actual"][2][5].recent, raw))
            for k, v in record.items():
                self.assertEqual(v, linked._score(m, proposed[k], 35, y, None))
            with self.assertRaises(ValueError):
                reader.prepare(
                    m, view, state, 35, [6, 2], [-1] * 8 + list(range(9, 17))
                )
            with self.assertRaises(ValueError):
                reader.score(m, proposed, 35, y, None, dict(score, first_nll=-1.0))
