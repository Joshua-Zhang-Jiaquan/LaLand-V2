"""The branch sees the past, active layers and its own hidden-state input only."""
import unittest
import torch

from equality_probe.run import predict, signature
from scattered_values import train
from soft_pairs.layer import Coupling, build, coupled, switch


def explicit(x, y, q, mode):
    # Independent loop over both tokens in an unbatched pair.
    scores = [(a @ b + q @ a + q @ b) / 4 for a in x for b in y]
    p = torch.stack(scores).softmax(0).reshape(16,16)
    if mode == "marginal":
        p = torch.outer(p.sum(1), p.sum(0))
    return sum(p[i,j]*x[i]*y[j] for i in range(16) for j in range(16))


class Scattered(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(104)
        torch.set_num_threads(1)

    def test_derivatives(self):
        for mode in ("marginal", "joint"):
            args = [torch.randn(d, requires_grad=True, dtype=torch.float64)
                    for d in ((16,16), (16,16), (16,))]
            x = explicit(*args, mode)
            y = coupled(*args, mode)
            cotan = torch.randn_like(x)
            torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
            gx, gy = [torch.autograd.grad(z, args, cotan) for z in (x,y)]
            for a, b in zip(gx,gy):
                torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

    def test_page_and_slot_exchange(self):
        x, y = torch.randn(2,3,16,16)
        q = torch.randn(3,16)
        for mode in ("marginal","joint"):
            a = coupled(x,y,q,mode)
            z = coupled(y.roll(-3,-2), x.flip(-2), q, mode)
            torch.testing.assert_close(z,a,rtol=2e-6,atol=2e-6)
        self.assertFalse(torch.allclose(coupled(x,y,q,"joint"), coupled(x,y,q,"marginal")))

    def test_incomplete_and_recent(self):
        for mode in ("marginal", "joint"):
            layer = Coupling(16,32,mode)
            torch.nn.init.normal_(layer.project.weight)
            plan = torch.randn(2,3,32,32,requires_grad=True)
            v = torch.randn(2,3,2,48,8,requires_grad=True)
            ok = torch.ones(2,3,48,dtype=torch.bool)
            ok[0,:,17] = False
            y = layer(plan,v,ok)
            self.assertEqual(torch.count_nonzero(y[0]), 0)
            self.assertGreater(torch.count_nonzero(y[1]), 0)
            z = v.detach().clone()
            z[:,:,:,:16] = torch.nan
            z[0] = torch.nan
            self.assertTrue(torch.equal(y, layer(plan,z,ok)))
            y.sum().backward()
            self.assertEqual(v.grad[:,:,:,:16].abs().sum(), 0)
            self.assertEqual(plan.grad[0].abs().sum(), 0)
            self.assertEqual(v.grad[0].abs().sum(), 0)

    def test_matched_students(self):
        q = train(2)
        for arm in ("P1", "P2"):
            plain, witness = build(arm, "native")
            a,_ = predict(plain,q,"intact")
            w = None
            for mode in ("marginal","joint"):
                net, key = build(arm, mode)
                self.assertEqual(witness, key)
                if w is not None:
                    self.assertEqual(signature(net),w)
                w = signature(net)
                b,_ = predict(net,q,"intact")
                self.assertTrue(torch.equal(a,b))
                b[:,91].sum().backward()
                self.assertGreater(net.pair.project.weight.grad.abs().sum(),0)
                torch.nn.init.normal_(net.pair.project.weight, std=0.03)
                with switch(net,"off"):
                    self.assertTrue(torch.equal(a,predict(net,q,"intact")[0]))
                self.assertEqual(net.pair.mode,mode)
                z, ids = predict(net,q,"intact")
                self.assertFalse(torch.equal(a,z))
                for other, hits in (predict(net,q,"intact",future=True),
                                   predict(net,q,"intact",order=q.order[::-1])):
                    self.assertEqual(ids,hits)
                    torch.testing.assert_close(z,other,rtol=0,atol=0.00002)
                scores, _ = predict(net,q,"no_memory")
                self.assertLessEqual((scores.amax(0)-scores.amin(0)).max().item(),0.00002)
