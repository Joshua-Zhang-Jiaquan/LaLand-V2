from unittest import TestCase

import torch

from adaptive_postings import reader, text
from architecture import corruption
from cycle_four import model
from evaluation.development import score_suffix
from one_index import reader as first


def tokens():
    x = torch.randint(25, 96, (1, 34, 16), generator=torch.Generator().manual_seed(3401))
    x[0, 2] = torch.arange(1, 17)
    x[0, 6, :8] = x[0, 2, 8:]
    x[0, 17, -8:] = x[0, 2, :8]
    return x.flatten(1)


class TestReader(TestCase):
    @torch.inference_mode()
    def test_common_prefix_and_frozen_weights(self):
        x = tokens()
        for arm in ("F1", "H2"):
            torch.manual_seed(42)
            native = model.make(arm, "tiny").eval()
            before = [p.requires_grad for p in native.parameters()]
            alt = reader.view(native)
            self.assertEqual(before, [p.requires_grad for p in native.parameters()])
            self.assertFalse(any(p.requires_grad for p in alt.parameters()))
            self.assertEqual(alt.cfg.address_policy, reader.VERSION)
            self.assertNotEqual(reader.VERSION, first.VERSION)
            scores, changed = text.paired(native, x)
            self.assertGreater(changed, 0)
            for score, net in zip(scores, (native, alt), strict=True):
                self.assertEqual(score, score_suffix(net, x, head_off=True)[0])
            state = native.commit(x[:, :-256])
            self.assertTrue(torch.equal(alt.commit(x[:, :-256]).index, state.index))
        with self.assertRaises(ValueError):
            reader.view(native.train())

    def test_checkpoint_replay_on_random_tiny_model(self):
        x = tokens()[:, :320].clone()
        x[:, 184:192] = x[:, 32:40]
        torch.manual_seed(42)
        net = reader.make("F2", "tiny")
        torch.manual_seed(42)
        torch.testing.assert_close(net.state_dict(), model.make("F2", "tiny").state_dict())
        noise = corruption(x, torch.zeros_like(x), 42, decoder="ar")

        def run(policy):
            net.zero_grad(set_to_none=True)
            loss = net(x, *noise, policy=policy, segment=64, group=2)[0].sum() / x.numel()
            loss.backward()
            grads = [p.grad for p in net.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            return loss.detach(), grads

        torch.testing.assert_close(run(None), run((1, 1024, 0)), rtol=2e-4, atol=2e-6)
