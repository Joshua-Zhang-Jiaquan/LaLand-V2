import unittest

import numpy as np
import torch
from torch.nn import functional as F

from adaptive_postings.unigram import reader as adaptive
from cycle_four import model
from evaluation import linked
from one_index.tests.test_reader import tokens
from relay_alignment import coverage, natural, reader


class TestNatural(unittest.TestCase):
    def test_all_documents(self):
        changes = np.zeros((4, 59, 5))
        changes[2, 0, :] = [0, 1, -0.5, 0.25, 0.75]
        changed = np.zeros((4, 59), dtype=bool)
        changed[2, 0] = True
        result = natural.describe(changes, changed, 1)
        self.assertEqual(result["targets"], 60416)
        self.assertEqual(result["active_targets"], 32)
        self.assertEqual(result["cue"]["better_documents"], 1)
        self.assertEqual(result["cue"]["gain"], 1 / 236)
        self.assertEqual(result["cue"]["gain_on_active"], 8)
        self.assertEqual(result["interaction"]["gain"], -0.25 / 236)
        self.assertEqual(result["cue_over_reversed"]["gain"], 0.25 / 236)
        self.assertEqual(result["cue"]["interval"][0], 0.0)
        changes[0, 1, 1] = 1
        with self.assertRaises(ValueError):
            natural.describe(changes, changed, 1)

    @torch.inference_mode()
    def test_text(self):
        x = tokens()
        # Supply an actual candidate token. An unsupported target can be insensitive
        # to source ranking at initialization when trust is exactly zero.
        x[0, 192] = x[0, 104]
        pair, active, cue, _ = coverage.decide(
            x.view(1, -1, 16).int(), torch.arange(12, 20, 2)
        )
        self.assertEqual(int(active.sum()), 1)
        for arm in ("F1", "F2"):
            torch.manual_seed(42)
            m = model.make(arm, "tiny").eval()
            a = adaptive.view(m)
            result = natural.scores(m, a, x, (pair, active, cue))
            self.assertEqual(result.shape, (5, 4, 32, 2))
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue(
                torch.equal(result[:1, 1:].expand(4, -1, -1, -1), result[1:, 1:])
            )
            self.assertTrue(torch.equal(result[0, ..., 1], result[1, ..., 1]))
            self.assertTrue(torch.equal(result[2, ..., 1], result[3, ..., 1]))
            self.assertTrue(torch.equal(result[0, ..., 1], result[4, ..., 1]))
            self.assertFalse(torch.equal(result[0], result[1]))
            with self.assertRaises(ValueError):
                natural.scores(m, a, x, (pair.flip(-1), active, cue))

    @torch.inference_mode()
    def test_ar_prefix_and_teacher_forcing(self):
        x = tokens()
        for arm in ("F1", "F2"):
            torch.manual_seed(42)
            m = model.make(arm, "tiny").eval()
            state = m.commit(x[:, :192])
            proposed = reader.prepare(
                m, adaptive.view(m), state, 35, [2, 6], [-1] * 8 + list(range(9, 17))
            )
            for name, bundle in proposed.items():
                control = "swapped" if name == "both" else "actual"
                generated = linked._predict(m, bundle, 35)[0]
                # The same clean shifted sequence supplies all 32 teacher-forced positions.
                gold = x[:, 192:224].view(1, 1, 32)
                hidden = m.denoise(gold, gold.new_ones((1, 1)), *bundle)[0]
                scores = m.score_slots(
                    hidden, bundle[2], (0, 0, slice(0, 4)), copy=True
                )
                target = gold[0, 0, :4]
                for n in (3, 4):
                    full = F.cross_entropy(scores[:n], target[:n])
                    deployed = linked._score(m, bundle, 35, target[:n], None)
                    self.assertAlmostEqual(
                        full.item(), deployed["causal_nll"], places=5
                    )
                for k in range(4):
                    for prefix in (generated[:k], target[:k]):
                        if name in ("both", "intermediate", "reversed"):
                            reader.verify_hidden(m, proposed[control], bundle, prefix)
                        partial = torch.full_like(gold, m.cfg.mask_id)
                        partial[0, 0, :k] = prefix
                        h = m.denoise(partial, partial.new_ones((1, 1)), *bundle)[0]
                        logits = m.score_slots(
                            h, bundle[2], (slice(None), 0, k), copy=True
                        )
                        if torch.equal(prefix, target[:k]):
                            torch.testing.assert_close(logits[0], scores[k])
                        if torch.equal(prefix, generated[:k]):
                            self.assertEqual(
                                logits.argmax().item(), generated[k].item()
                            )
