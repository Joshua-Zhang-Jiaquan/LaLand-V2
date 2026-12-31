import math
import unittest
from unittest.mock import patch

import torch

from block_trust.runtime import fuse, mix, score_slots, teacher_forced, update
from cycle_four import model
from remote_cues.intervention import prepare


class TestBlockTrust(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_streaming_scan_and_independent_sequence_oracle(self):
        # Enumerate the two expert paths by multiplying probabilities in FP64.
        a, b = torch.rand(2, 69, dtype=torch.float64).mul(0.8).add(0.1)
        s, scored = teacher_forced(a.log(), b.log())
        self.assertEqual(s.dtype, torch.float32)
        for start in range(0, a.numel(), 32):
            pa = pb = 1.0
            state = torch.tensor(0.0)
            window = slice(start, start + 32)
            for i in range(start, min(start + 32, a.numel())):
                x, y = a[i].item(), b[i].item()
                self.assertAlmostEqual(s[i].item(), math.log(pa / pb), places=5)
                self.assertAlmostEqual(
                    scored[i].item(), math.log((pa * x + pb * y) / (pa + pb)), places=5
                )
                torch.testing.assert_close(state, s[i], atol=3e-6, rtol=1e-6)
                distribution = torch.tensor([[x, 1 - x], [y, 1 - y]]).log()
                estimate = mix(state, *distribution)
                torch.testing.assert_close(estimate[0], scored[i])
                state = update(state, *distribution[:, 0])
                pa *= x
                pb *= y
            total = scored[window].double().sum().item()
            self.assertAlmostEqual(total, math.log((pa + pb) / 2), places=5)
            self.assertGreaterEqual(total, math.log(max(pa, pb)) - math.log(2) - 1e-5)

    def test_current_and_future_evidence_do_not_affect_prior(self):
        a, b = -torch.rand(2, 2, 3, 64)
        odds, scores = teacher_forced(a, b)
        changed = a.clone()
        changed[0, 1, 12:32] = -1e7
        other, other_scores = teacher_forced(changed, b)
        self.assertTrue(torch.equal(odds[..., :13], other[..., :13]))
        self.assertTrue(torch.equal(scores[..., :12], other_scores[..., :12]))
        self.assertTrue(torch.equal(scores[..., 32:], other_scores[..., 32:]))
        self.assertTrue(torch.equal(odds[1], other[1]))
        self.assertTrue(torch.equal(odds[:, 0], other[:, 0]))
        self.assertFalse(odds[..., ::32].any())
        self.assertNotEqual(odds[0, 1, 13].item(), other[0, 1, 13].item())

    def test_extreme_odds_preserve_rare_channel(self):
        s = torch.tensor([-1000.0, -20.0, 0.0, 20.0, 1000.0])
        a = torch.tensor([0.0, -2000.0]).expand(len(s), -1)
        b = a.flip(-1)
        result = mix(s, a, b)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result.exp().sum(-1), torch.ones_like(s))
        torch.testing.assert_close(result[0], torch.tensor([-1000.0, 0.0]))
        torch.testing.assert_close(result[-1], torch.tensor([0.0, -1000.0]))
        self.assertAlmostEqual(result[3, 1].item(), -20.0, places=5)
        new = update(s.half(), a[:, 0].half(), b[:, 0].half())
        self.assertEqual(new.dtype, torch.float32)
        torch.testing.assert_close(new, s + 2000)

    def test_invalid_observations(self):
        s = torch.zeros(2)
        with self.assertRaises(ValueError):
            update(s, s, s[:, None])
        with self.assertRaises(ValueError):
            mix(s, s, s)
        for value in (math.nan, math.inf, -math.inf, 0.1):
            with self.assertRaises(ValueError):
                teacher_forced(s, torch.tensor([0.0, value]))

    @torch.inference_mode()
    def test_real_reader_one_projection_and_sparse_equivalence(self):
        for arm in ("F1", "F2"):
            reader = model.make(arm, "tiny").eval()
            # Repeated source IDs exercise duplicate pooling on real pages.
            x = torch.randint(0, 5, (2, 256))
            _, _, bank, h = prepare(reader, x, 64)
            s = torch.tensor([[0.0, 20.0], [-20.0, 1.75]])
            head = reader.copy_head
            with patch.object(reader, "logits", wraps=reader.logits) as logits, patch.object(
                head, "terms", wraps=head.terms
            ) as pointer:
                predicted, a, b = score_slots(reader, h, bank, 7, s)
                self.assertEqual(logits.call_count, 1)
                self.assertEqual(pointer.call_count, 1)
            for enabled, actual in ((True, a), (False, b)):
                expert = reader.score_slots(h, bank, 7, copy=enabled).float().log_softmax(-1)
                torch.testing.assert_close(actual, expert)
            self.assertGreater((a - b).abs().max().item(), 1e-4)
            torch.testing.assert_close(predicted.exp().sum(-1), torch.ones_like(s))
            # Independent dense probability oracle for the effective gate.
            terms = head.terms(h, bank[5])
            selected = type(terms)(*(t[:, :, 7] for t in terms))
            merged = fuse(s, selected)
            self.assertIs(merged.pointer, selected.pointer)
            probs = b.exp() * merged.log_keep.exp()[..., None]
            source = merged.log_copy.exp()[..., None] * merged.pointer.exp()
            probs.scatter_add_(-1, bank[5].ids, source.masked_fill(~bank[5].valid, 0))
            torch.testing.assert_close(predicted.exp(), probs, atol=2e-7, rtol=1e-5)

    @torch.inference_mode()
    def test_real_reader_prediction_is_prefix_only(self):
        reader = model.make("F2", "tiny").eval()
        x = torch.randint(0, 96, (1, 256))
        y = x.clone()
        y[:, -32 + 10 :] = (y[:, -32 + 10 :] + 1) % 96

        def prior_and_prediction(context):
            _, _, bank, h = prepare(reader, context, 32)
            take = (slice(None), 0, slice(None))
            _, a, b = score_slots(reader, h, bank, take, torch.zeros(1, 32))
            ids = context[:, -32:, None]
            s, _ = teacher_forced(a.gather(-1, ids).squeeze(-1), b.gather(-1, ids).squeeze(-1))
            return s[:, :11], mix(s, a, b)[:, :11]

        for left, right in zip(prior_and_prediction(x), prior_and_prediction(y), strict=True):
            torch.testing.assert_close(left, right)

    @torch.inference_mode()
    def test_disabled_pointer(self):
        reader = model.make("F2", "tiny").eval()
        x = torch.randint(0, 96, (2, 256))
        _, _, bank, h = prepare(reader, x, 64)
        take = (slice(None), 0, 12)
        s = torch.tensor([-30.0, 70.0])
        expected = reader.logits(h[take]).float().log_softmax(-1)
        with patch.object(reader.copy_head, "combine", side_effect=AssertionError):
            for local_bank, enabled in ((bank, False), (bank[:5], True)):
                result = score_slots(reader, h, local_bank, take, s, copy=enabled)
                self.assertTrue(all(torch.equal(row, expected) for row in result))
                _, a, b = result
                self.assertTrue(torch.equal(update(s, a[:, 0], b[:, 0]), s))


if __name__ == "__main__":
    unittest.main()
