"""Compare four gathered likelihoods to dense vocabulary and real copy-head paths."""

from types import SimpleNamespace
from unittest import TestCase
import torch
import torch.nn.functional as F

from architecture.copy_read import CopyHead, CopyRead
from paired_objective.scores import corrected_scores


class ScoreTest(TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.choices = torch.tensor([0, 3, 7, 5])

    def fixture(self):
        ids = torch.arange(32) % 13
        ids[1] = 0
        valid = torch.arange(32) < 10
        v = torch.randn(24, dtype=torch.float64, requires_grad=True)
        q = torch.randn(32, dtype=torch.float64, requires_grad=True)
        p = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
        vals = F.log_softmax(q.masked_fill(~valid, -1e30), -1)
        return (
            v,
            q,
            p,
            dict(
                gold_nll=-v.log_softmax(0)[3],
                choices=self.choices,
                column=1,
                ids=ids,
                valid=valid,
                pointer=vals,
                log_keep=F.logsigmoid(-p),
                log_copy=F.logsigmoid(p),
            ),
        )

    def test_probability_and_gradients(self):
        v, q, p, kw = self.fixture()
        s = corrected_scores(v, **kw).log_softmax(0)
        pointer = v.new_zeros(v.numel()).scatter_add(0, kw["ids"], kw["pointer"].exp())
        dense = (v.softmax(0) * (-p).sigmoid() + pointer * p.sigmoid())[self.choices]
        target = (dense / dense.sum()).log()
        torch.testing.assert_close(s, target, rtol=1e-12, atol=1e-12)
        g1, g2 = [
            torch.autograd.grad(x.square().sum(), (v, q, p), retain_graph=True)
            for x in (s, target)
        ]
        for a, b in zip(g1, g2, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        self.assertGreater(
            abs(float(g1[0][17])), 1e-8
        )  # normalization still differentiable

    def test_empty_and_unsupported(self):
        v, _, _, kw = self.fixture()
        kw.update(ids=torch.full((32,), 11))
        torch.testing.assert_close(
            corrected_scores(v, **kw), v[self.choices], atol=0, rtol=0
        )
        kw.update(
            valid=torch.zeros(32, dtype=torch.bool),
            log_keep=v.new_zeros(()),
            log_copy=v.new_full((), -torch.inf),
        )
        torch.testing.assert_close(
            corrected_scores(v, **kw), v[self.choices], atol=0, rtol=0
        )

    def test_bad_inputs(self):
        v, _, _, kw = self.fixture()
        for alt in (
            dict(column=-1),
            dict(column=True),
            dict(choices=torch.tensor([0, 3, 7, 7])),
            dict(gold_nll=kw["gold_nll"].detach()),
            dict(ids=torch.full((32,), 99)),
            dict(pointer=kw["pointer"] - 2),
            dict(log_keep=v.new_tensor(-4)),
        ):
            with self.assertRaises(ValueError):
                corrected_scores(v, **{**kw, **alt})

    def test_real_copy_head(self):
        head = CopyHead(SimpleNamespace(copy_dim=8, d_model=16, kv_heads=2, dh=8))
        hidden = torch.randn(4, 1, 32, 16, requires_grad=True)
        keys = torch.randn(4, 1, 32, 8, requires_grad=True)
        logits = torch.randn(4, 57, requires_grad=True)
        ids = torch.randint(10, 50, (4, 1, 32))
        ids[0, 0, :5] = torch.tensor([0, 0, 7, 7, 7])
        ids[1, 0, :3] = torch.tensor([3, 3, 5])
        ids[2, 0, 5] = 0
        valid = torch.ones_like(ids, dtype=torch.bool)
        valid[2, 0, 5] = False
        valid[3] = False
        read = CopyRead(ids, keys, valid)
        slot = 7
        sel = (slice(None), 0, slot)
        vocab = F.cross_entropy(logits, self.choices, reduction="none")
        pointer, keep, copy = head.terms(hidden, read)
        z = torch.stack(
            [
                corrected_scores(
                    logits[i],
                    vocab[i],
                    self.choices,
                    i,
                    ids=ids[i, 0],
                    valid=valid[i, 0],
                    pointer=pointer[i, 0, slot],
                    log_keep=keep[i, 0, slot],
                    log_copy=copy[i, 0, slot],
                )
                for i in range(4)
            ]
        )
        dense = head.combine(logits, hidden, read, sel)[:, self.choices]
        z, dense = [x.log_softmax(-1) for x in (z, dense)]
        torch.testing.assert_close(z, dense, rtol=2e-6, atol=2e-6)
        # k projects source values before this slot. Here we pass the projected keys.
        inputs = (keys, hidden, logits, head.q.weight, head.gate.weight, head.relative)
        g1, g2 = [
            torch.autograd.grad(x.diag().sum(), inputs, retain_graph=True)
            for x in (z, dense)
        ]
        for a, b in zip(g1, g2, strict=True):
            torch.testing.assert_close(a, b, rtol=4e-6, atol=4e-6)
