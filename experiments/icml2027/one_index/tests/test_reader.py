import unittest
from unittest import mock

import torch
from architecture import corruption, lexical
from cycle_four import model as standard
from one_index import reader
from evaluation import linked


def tokens():
    gen = torch.Generator().manual_seed(3401)
    x = torch.randint(25, 96, (1, 20, 16), generator=gen)
    x[0, 2] = torch.arange(1, 17)
    x[0, 6, :8] = x[0, 2, 8:]
    x[0, 11, -8:] = x[0, 2, :8]
    return x.flatten(1)


class TestIntervention(unittest.TestCase):
    @torch.inference_mode()
    def test_consequence(self):
        x = tokens()[:, :192]
        for arm in standard.ARMS:
            torch.manual_seed(42)
            native = standard.make(arm, "tiny").eval()
            before = [p.requires_grad for p in native.parameters()]
            altered = reader.view(native)
            self.assertEqual(before, [p.requires_grad for p in native.parameters()])
            self.assertFalse(any(p.requires_grad for p in altered.parameters()))
            self.assertEqual(altered.cfg.address_policy, reader.VERSION)
            state = native.commit(x)
            alt = altered.commit(x)
            self.assertTrue(torch.equal(state.index, alt.index))
            self.assertTrue(torch.equal(state.full, alt.full))
            with mock.patch.object(lexical, "lookup", wraps=lexical.lookup) as calls:
                direct, pos = linked._read(native, state, 42, "learned")
                result, address = linked._read(altered, state, 42, "learned")
            self.assertEqual(calls.call_count, 1)
            self.assertEqual(address["pages"], [2, 6])
            self.assertNotEqual(address["pages"], pos["pages"])
            expect, _ = linked._read(native, state, 42, "oracle", [2, 6])
            self.assertTrue(torch.equal(result[1], expect[1]))
            for left, right in zip(result[2][:5], expect[2][:5], strict=True):
                self.assertTrue(torch.equal(left, right))
            self.assertTrue(torch.equal(result[2][5].ids, expect[2][5].ids))
            torch.testing.assert_close(
                linked._predict(altered, result, 42),
                linked._predict(native, expect, 42),
            )
            # The full prefix remains unaltered when the two readers share it.
            self.assertTrue(torch.equal(native.commit(x).full, state.full))

    def test_gradients(self):
        x = tokens()
        for arm in ("F2", "H2"):
            torch.manual_seed(42)
            m = reader.make(arm, "tiny")
            torch.manual_seed(42)
            original = standard.make(arm, "tiny")
            torch.testing.assert_close(m.state_dict(), original.state_dict())

            def cost(policy):
                m.zero_grad(set_to_none=True)
                noise = corruption(x, torch.zeros_like(x), 42, decoder="ar")
                loss = (
                    m(x, *noise, policy=policy, segment=64, group=2)[0].sum()
                    / x.numel()
                )
                loss.backward()
                grad = [p.grad for p in m.parameters() if p.requires_grad]
                self.assertTrue(
                    all(t is not None and torch.isfinite(t).all() for t in grad)
                )
                return loss.detach(), grad

            torch.testing.assert_close(
                cost(None), cost((1, 1024, 0)), rtol=2e-4, atol=2e-6
            )

    def test_guard(self):
        with self.assertRaises(ValueError):
            reader.view(standard.make("H1", "tiny"))
        with self.assertRaises(ValueError):
            reader.Reader(standard.preset("F1", "tiny"))
