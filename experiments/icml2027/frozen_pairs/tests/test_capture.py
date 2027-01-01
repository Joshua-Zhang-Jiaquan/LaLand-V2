"""Model and file tests for the integrated CPU verification environment."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from equality_probe import run as base
from frozen_pairs import _write, load
from frozen_pairs.capture import _controls, _pool, _reference, extract
from frozen_pairs.protocol import SCHEMA, cases


class Features(TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.net = base.model_for("P2").eval().requires_grad_(False)

    def test_actual_archive_and_masked_controls(self):
        start = base.signature(self.net)
        panel = [next(cases()), next(x for x in cases() if x.split == "binding")]
        for case in panel:
            data = extract(self.net, case.q)
            self.assertEqual(data.raw.shape, (4, 2, 16, 16))
            self.assertEqual(data.pooled.shape, (4, 2, 16))
            self.assertFalse(data.raw.requires_grad or data.pooled.requires_grad)
            _reference(self.net, case, data, "intact")
            no_memory, hits = _reference(self.net, case, data, "no_memory")
            self.assertEqual(hits, [False] * 4)
            self.assertLessEqual(
                base.max_change(no_memory, no_memory[:1].expand_as(no_memory)), 2e-5
            )
            errors = dict(permutation=0.0, future=0.0)
            _controls(self.net, case.q, data, errors)
            self.assertLessEqual(max(errors.values()), 2e-5)
            with self.assertRaises(ValueError):
                _reference(self.net, case, data._replace(pages=data.pages.flip(-1)), "intact")
        self.assertEqual(base.signature(self.net), start)

    def test_hook_cleanup(self):
        with patch.object(self.net.refiner, "forward", side_effect=RuntimeError()):
            with self.assertRaises(RuntimeError):
                extract(self.net, next(cases()).q)
        self.assertFalse(self.net.refiner._forward_hooks)

    def test_each_page_uses_its_own_softmax_and_slot_zero(self):
        values = torch.arange(2 * 48 * 3, dtype=torch.float32).reshape(1, 1, 2, 48, 3).sin()
        valid = torch.ones(1, 1, 48, dtype=torch.bool)
        logits = torch.zeros(1, 1, 32, 32)
        logits[..., 0, 4] = 2
        logits[..., 0, 26] = -2
        logits[..., 1:, 0] = 20
        expected = []
        for j in range(2):
            page = values[0, 0, :, 16 * (j + 1) : 16 * (j + 2)].transpose(0, 1).reshape(16, -1)
            weight = logits[0, 0, 0, j * 16 : (j + 1) * 16].softmax(-1)
            average = (page * weight[:, None]).sum(0)
            expected.append(average / (average.square().mean() + 1e-6).sqrt())
        torch.testing.assert_close(
            _pool(logits, values, valid)[0], torch.stack(expected), atol=2e-6, rtol=1e-5
        )
        valid[..., 17] = False
        with self.assertRaises(ValueError):
            _pool(logits, values, valid)


class Storage(TestCase):
    def test_private_roundtrip_and_corruption(self):
        data = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in SCHEMA.items()}
        data["bits"][:] = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (288, 1))
        data["labels"][:] = np.tile([1, 0, 0, 1], 288)
        audit = dict(
            quartets=288,
            replayed_scores=192,
            max_error=dict(permutation=0.0, future=0.0, no_memory=0.0),
        )
        synthetic = dict(fixture=True)
        with TemporaryDirectory() as tmp, patch("frozen_pairs.identity", return_value=synthetic):
            root = Path(tmp).resolve() / "toy"
            pin = _write(root, data, audit, synthetic)
            result = load(root, pin)
            for name, item in result.items():
                self.assertFalse(item.flags.writeable)
                self.assertTrue(np.array_equal(item, data[name]))
                self.assertTrue(
                    np.array_equal(item, np.load(root / f"{name}.npy", allow_pickle=False))
                )
            with self.assertRaises(ValueError):
                _write(root, data, audit, synthetic)
            with self.assertRaises(ValueError):
                load(root, "0" * 64)
            path = root / "labels.npy"
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + b"\x00")
            with self.assertRaises(ValueError):
                load(root, pin)
