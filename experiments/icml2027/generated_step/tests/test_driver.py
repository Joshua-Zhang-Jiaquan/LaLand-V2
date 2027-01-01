"""Check comparison tolerances and input guardrails without a process group."""

from unittest import TestCase
from unittest.mock import patch

import torch

from generated_step import driver as d


class Agreement(TestCase):
    def test_symmetric_band_and_exactness(self):
        a = {"tiny": torch.tensor([0.0, -1.0]), "large": torch.tensor([1000.0])}
        b = {"tiny": torch.tensor([8e-6, -1.001]), "large": torch.tensor([1001.0])}
        self.assertEqual(
            d.compare(a, a), {"max_abs": 0.0, "max_fraction": 0.0, "exact": True}
        )
        m = d.compare(a, b)
        self.assertEqual(m, d.compare(b, a))
        self.assertFalse(m["exact"])
        self.assertAlmostEqual(m["max_fraction"], 0.8)
        self.assertAlmostEqual(m["max_abs"], 1.0)
        for name, other in [("tiny", [1.01e-5, -1.0]), ("large", [1002.1])]:
            with self.assertRaises(ValueError):
                d.compare(a, {**b, name: torch.tensor(other)})

    def test_bad_inventories(self):
        a = {"x": torch.tensor([1.0])}
        for item in (
            {},
            {"y": a["x"]},
            {"x": 1.0},
            {"x": torch.tensor([float("inf")])},
            {"x": torch.tensor([float("nan")])},
            {"x": torch.tensor([[1.0]])},
            {"x": a["x"].double()},
            {"x": torch.tensor([])},
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                d.compare(a, item)

    def test_cpu_requires_prepared_environment(self):
        with (
            patch.dict(d.os.environ, {"CUDA_VISIBLE_DEVICES": "0"}),
            self.assertRaises(ValueError),
        ):
            d._cpu()
        with (
            patch.dict(d.os.environ, {"CUDA_VISIBLE_DEVICES": ""}),
            patch.object(d.dist, "is_initialized", return_value=False),
            self.assertRaises(ValueError),
        ):
            d.run()
