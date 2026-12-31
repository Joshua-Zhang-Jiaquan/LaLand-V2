import json
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from shared_text import PANEL, BYTES, verify, report
from shared_text.bounded import Groups, project


class TestScoring(unittest.TestCase):
    def test_grouped_attention(self):
        torch.manual_seed(321)
        for dtype in (torch.float32, torch.bfloat16):
            for heads, kv in ((16, 4), (8, 2), (4, 4)):
                q, k, v = [
                    torch.randn(1, h, 127, 64, dtype=dtype) for h in (heads, kv, kv)
                ]
                kwargs = dict(
                    is_causal=True, dropout_p=0.0, enable_gqa=heads != kv, scale=1 / 8
                )
                original = F.scaled_dot_product_attention(q, k, v, **kwargs)
                with Groups() as g:
                    result = F.scaled_dot_product_attention(q, k, v, **kwargs)
                self.assertEqual(g.calls, 1)
                torch.testing.assert_close(original, result, atol=0, rtol=0)
                with self.assertRaises(ValueError), Groups():
                    F.scaled_dot_product_attention(
                        q, k, v, enable_gqa=True, is_causal=False
                    )
                self.assertTrue(
                    torch.equal(
                        original, F.scaled_dot_product_attention(q, k, v, **kwargs)
                    )
                )

    def test_projection(self):
        torch.manual_seed(991)
        for dtype in (torch.float32, torch.bfloat16):
            head = torch.randn(519, 128, dtype=dtype)
            hidden = torch.randn(70, 128, dtype=dtype)
            y = torch.randint(0, 512, (70,))
            # A padded/unassigned column still contributes to the denominator.
            head[518] = hidden[0] * 10
            native = torch.cat(
                [
                    F.cross_entropy(F.linear(h, head).float(), l, reduction="none")
                    for h, l in zip(hidden.split(32), y.split(32), strict=True)
                ]
            )
            actual = project(hidden, head, y, tile=128)
            self.assertAlmostEqual(actual, native.double().mean().item(), places=5)
            self.assertLess(project(hidden, head[:512], y, tile=128), actual)
            head[518, 8] = float("nan")
            with self.assertRaises(ValueError):
                project(hidden, head, y, tile=128)

    def test_ids_and_receipts(self):
        with self.assertRaises(ValueError):
            verify([])
        meta = dict(nbytes=300, domain="english", id=0)
        with self.assertRaises(ValueError):
            verify([(meta, [248044] * 4096)])
        with self.assertRaises(ValueError):
            report([(dict(meta, domain=d), 1) for d in BYTES for _ in range(4)])
        folder = Path(__file__).resolve().parents[4] / "results/icml2027/cycle-two"
        for key in ("qwen4b", "qwen4b-base"):
            receipt = json.loads((folder / f"{key}-development.json").read_text())
            self.assertEqual(receipt["panel"], PANEL)
            self.assertEqual(
                {d: v["bytes"] for d, v in receipt["domains"].items()}, BYTES
            )
