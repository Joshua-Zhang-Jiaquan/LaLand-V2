"""CPU-only arithmetic, storage and tie-order controls."""

from collections import Counter
from unittest import TestCase
import torch
from torch.nn import functional as F

from projection_grad.candidate import _CastAndPad
from state_chain.link import Link
from stream_cast.replay import exact


def interleaved(mode):
    table = torch.zeros(4, 2, requires_grad=True)
    payload = table.detach()[:3].bfloat16()
    cursor = table
    outputs, derivatives = [], []
    for i, scalar in enumerate((-(2**24), 2**24)):
        if i:
            # Forward order CE, tied embedding, CE.
            src = cursor if mode == "tied" else table
            outputs.append(F.embedding(torch.tensor([0]), src))
            derivatives.append(torch.ones(1, 2))
        if mode == "direct":
            item = _CastAndPad.apply(table.view_as(table), payload, Counter())
        else:
            cursor, item = Link.apply(cursor, payload, Counter())
        outputs.append(item)
        derivatives.append(torch.full_like(item, scalar))
    torch.autograd.backward(outputs, derivatives)
    return table.grad[0, 0].item()


class Ordered(TestCase):
    def test_rounding(self):
        self.assertEqual(interleaved("direct"), 0.0)
        self.assertEqual(interleaved("only"), 1.0)
        self.assertEqual(interleaved("tied"), 0.0)

    def test_storage_and_values(self):
        gen = torch.Generator().manual_seed(13)
        table = torch.randn(23, 8, generator=gen, requires_grad=True)
        payload = table.detach()[:17].bfloat16()
        for present in (False, True):
            tile = torch.randn(8, 17, generator=gen).bfloat16().T
            tile[1, 2] = -0.0
            later = torch.randn(8, 23, generator=gen).T
            later[1, 2] = -0.0
            later[17:, 0] = -4.5
            original = [x.clone() for x in (table, payload, tile, later)]
            versions = [x._version for x in (table, payload, tile, later)]
            results = []
            for _ in range(2):
                witness = Counter()
                full, active = Link.apply(table, payload, witness)
                self.assertEqual(full.data_ptr(), table.data_ptr())
                self.assertEqual(active.data_ptr(), payload.data_ptr())
                self.assertTrue(full.requires_grad and active.requires_grad)
                if present:
                    (out,) = torch.autograd.grad((full, active), table, (later, tile))
                else:
                    (out,) = torch.autograd.grad(active, table, tile)
                self.assertEqual(witness["backward"], 1)
                want = F.pad(tile.float(), (0, 0, 0, 6))
                if present:
                    want = later + want
                exact(out, want, "prefix and padding")
                results.append(out)
            all_tensors = (table, payload, tile, later, *results)
            self.assertEqual(len({x.untyped_storage().data_ptr() for x in all_tensors}), 6)
            exact(original, list(all_tensors[:4]), "mutation")
            self.assertEqual(versions, [x._version for x in all_tensors[:4]])

    def test_signed_padding_limit(self):
        # Outside the normal embedding path, a supplied negative zero in
        # padding remains negative on copy. Adding positive zero would clear it.
        w = torch.ones(7, 2, requires_grad=True)
        p = w[:6].detach().bfloat16()
        full, active = Link.apply(w, p, Counter())
        later = torch.zeros_like(w)
        later[6, 1] = -0.0
        (result,) = torch.autograd.grad((full, active), w, (later, torch.ones_like(p)))
        self.assertTrue(torch.signbit(result[6, 1]).item())
        self.assertFalse(torch.signbit((later + torch.zeros_like(w))[6, 1]).item())

    def test_guards(self):
        w = torch.ones(7, 2, requires_grad=True)
        p = w[:6].detach().bfloat16()
        for a, b in (
            (w.detach(), p),
            (w, p.float()),
            (w, w.detach().bfloat16()),
            (w, p.clone().requires_grad_()),
        ):
            with self.assertRaises(ValueError):
                Link.apply(a, b, Counter())
        _, out = Link.apply(w, p.detach(), Counter())
        with self.assertRaisesRegex(ValueError, "first-order"):
            torch.autograd.grad(out.sum(), w, create_graph=True)
