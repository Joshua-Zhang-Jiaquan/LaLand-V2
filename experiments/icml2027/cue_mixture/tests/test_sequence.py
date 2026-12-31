from unittest import TestCase
from unittest.mock import patch
import math

import torch
from torch.nn import functional as F

from adaptive_postings.unigram import reader as adaptive
from cycle_four import model
from cue_mixture import heads, posterior, losses, block_loss, decode
from evaluation import linked
from one_index.tests.test_reader import tokens
from relay_alignment import reader


class TestSequence(TestCase):
    def test_causal_teacher(self):
        x = torch.rand(
            (2, 5, 32, 2),
            generator=torch.Generator().manual_seed(42),
            dtype=torch.float64,
            requires_grad=True,
        )
        result = losses(x)
        check = block_loss(x)
        torch.testing.assert_close(result.sum(-1), check)
        self.assertTrue((check <= x.sum(-2).min(-1).values + math.log(2)).all())
        torch.testing.assert_close(
            torch.autograd.grad(result.sum(), x)[0],
            torch.autograd.grad(check.sum(), x)[0],
        )
        y = x.detach().clone()
        y[0, 1, 12:] = 100.0
        self.assertTrue(torch.equal(posterior(y)[:, :, :13], posterior(x)[:, :, :13]))
        self.assertTrue(torch.equal(posterior(y)[1], posterior(x)[1]))

    @torch.inference_mode()
    def test_real_head_and_tree(self):
        for role in ("F1", "F2"):
            torch.manual_seed(42)
            m = model.make(role, "tiny").eval()
            # Ensure that copy mass and ranking can both differ.
            m.copy_head.reliability.bias.fill_(0.75)
            variant = adaptive.view(m)
            x = tokens()
            past = m.commit(x[:, :192])
            live, _ = linked._read(variant, past, 33, "learned")
            active, cue = reader.propose(live[2])
            self.assertTrue(active.item())
            other = reader.substitute(live, cue)
            draws = decode.generate(m, live)
            self.assertEqual(draws["fixed"]["ids"][0], draws["posterior"]["ids"][0])
            for key, bundle in [("actual", live), ("intermediate", other)]:
                gen, logit, _ = linked._predict(m, bundle, 33)
                self.assertEqual(draws[key]["ids"], gen.tolist())
                self.assertAlmostEqual(
                    draws[key]["confidence"], float(logit.softmax(-1).max()), places=5
                )
            with (
                patch.object(m, "denoise", wraps=m.denoise) as dec,
                patch.object(m, "logits", wraps=m.logits) as logits,
            ):
                post = decode.generate(m, live, ("posterior",))
                self.assertEqual(post["posterior"], draws["posterior"])
                self.assertEqual((dec.call_count, logits.call_count), (4, 4))
            labels = x[:, 192:224].view(1, 1, 32)
            with (
                patch.object(m, "denoise", wraps=m.denoise) as dec,
                patch.object(m, "logits", wraps=m.logits) as logits,
            ):
                total, channels, mask = decode.observe(m, live, labels)
                self.assertEqual((dec.call_count, logits.call_count), (1, 1))
            self.assertTrue(mask.item())
            torch.testing.assert_close(total, losses(channels).sum(-1))
            ps = []
            for bundle in (live, other):
                h = m.denoise(labels, labels.new_ones((1, 1)), *bundle)[0]
                p = m.score_slots(h, bundle[2], (0, 0, slice(None))).softmax(-1)
                ps.append(p)
            prob = torch.stack(ps, dim=-1)
            observed = prob[torch.arange(32), labels.flatten()]
            torch.testing.assert_close(
                -observed.log(), channels[0, 0], rtol=1.0e-5, atol=3.0e-6
            )
            mixture = (prob * posterior(channels[0, 0])[:, None, :].exp()).sum(-1)
            torch.testing.assert_close(
                mixture[torch.arange(32), labels.flatten()],
                losses(channels[0, 0]).neg().exp(),
            )
            self.assertEqual(mixture[0].argmax().item(), draws["posterior"]["ids"][0])

    @torch.inference_mode()
    def test_no_activation(self):
        torch.manual_seed(42)
        m = model.make("F2", "tiny").eval()
        x = tokens()
        past = m.commit(x[:, :224])
        live, _ = linked._read(adaptive.view(m), past, 33, "learned")
        result = decode.generate(m, live)
        self.assertTrue(all(v == result["actual"] for v in result.values()))
        total, ch, mask = decode.observe(m, live, x[:, 224:256].view(1, 1, 32))
        self.assertFalse(mask.item())
        self.assertTrue(torch.equal(total, ch[..., 0].sum(-1)))

    def test_actual_weights_and_backprop(self):
        torch.manual_seed(42)
        m = adaptive.make("F2", "tiny").eval()
        x = tokens()
        x[0, 192:196] = x[0, 104:108]
        with torch.no_grad():
            m.copy_head.reliability.bias.fill_(0.6)
            state = m.commit(x[:, :192])
            live, _ = linked._read(m, state, 42, "learned")
        y = x[:, 192:224].view(1, 1, -1)
        other = reader.substitute(live, reader.propose(live[2])[1])
        trainable = (
            m.copy_head.q.weight,
            m.copy_head.reliability.weight,
            m.copy_head.shift.weight,
            m.table.weight,
        )
        loss, xpair, active = decode.observe(m, live, y)
        self.assertTrue(active.item())
        grad = torch.autograd.grad(loss.sum(), trainable)
        choices = []
        for b in (live, other):
            h = m.denoise(y, y.new_ones((1, 1)), *b)[0]
            scores = m.score_slots(h, b[2], (0, 0, slice(None)))
            choices.append(F.cross_entropy(scores, y.flatten(), reduction="sum"))
        reference = math.log(2) - torch.logsumexp(-torch.stack(choices), 0)
        other_grad = torch.autograd.grad(reference, trainable)
        torch.testing.assert_close(reference, loss.squeeze())
        for a, b in zip(grad, other_grad, strict=True):
            self.assertGreater(float(b.abs().max()), 0)
            torch.testing.assert_close(a, b, rtol=2.0e-4, atol=6.0e-5)
