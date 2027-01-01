from unittest import TestCase
import torch
from edit_signal import run as sut


class TestSignal(TestCase):
    def test_pure_interaction_and_additive(self):
        x = torch.tensor([[1., 4.], [-1., 4.], [-1., 4.], [1., 4.]])
        t = sut.split(x)
        self.assertEqual(t["main"], 0.)
        self.assertAlmostEqual(t["joint"], 2**-.5)
        self.assertAlmostEqual(t["joint_ratio"], 17**-.5)
        self.assertEqual(sut.split(torch.arange(4.))["joint_ratio"], 0.)
        self.assertIsNone(sut.split(x*0)["main_ratio"])
        with self.assertRaises(ValueError):
            sut.split(x[1:])

    def test_same_prediction_and_clean_hooks(self):
        torch.set_num_threads(1)
        for product in (False, True):
            net = sut.build("P2", "product") if product else sut.base.model_for("P2")
            start = sut.base.signature(net)
            q = sut.quartet(False, 3, 640)
            x, flags, y = sut.capture(net, q, product)
            self.assertEqual("comparison" in x, product)
            self.assertEqual(y["hits"], [True]*4)
            m = x["margin"]
            self.assertAlmostEqual(m["joint"], abs(flags["joint_sign"]), places=12)
            self.assertAlmostEqual(m["main"]**2 + m["joint"]**2, flags["spread"]**2, places=12)
            self.assertGreater(x["edited"]["main"], 0.)
            self.assertEqual(start, sut.base.signature(net))
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in net.refiner.modules()))
