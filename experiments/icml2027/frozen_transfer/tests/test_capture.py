"""Small synthetic tests for the integrated CPU environment."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from frozen_transfer import SCHEMA, _check, _write, load
from frozen_transfer.protocol import cases, identity


class PrivateCapture(TestCase):
    def test_round_trip_and_rejections(self):
        import numpy as np
        import frozen_pairs

        source = identity()
        arrays = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in SCHEMA.items()}
        arrays["bits"][:] = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (480, 1))
        arrays["labels"][:] = np.tile([1, 0, 0, 1], 480)
        audit = dict(
            quartets=480,
            ordered_pairs=1920,
            max_error=dict(permutation=0.0, future=0.0, no_memory=0.0),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "toy"
            pin = _write(root, arrays, audit, source)
            result = load(root, pin)
            for k, v in result.items():
                self.assertTrue(np.array_equal(v, arrays[k]))
                self.assertFalse(v.flags.writeable)
                with self.assertRaises(ValueError):
                    v.setflags(write=True)
            with self.assertRaises(ValueError):
                _write(root, arrays, audit, source)
            with self.assertRaises(ValueError):
                load(root, "0" * 64)
            with self.assertRaises(ValueError):
                frozen_pairs.load(root, pin)
            path = root / "bits.npy"
            path.write_bytes(path.read_bytes()[:-1] + bytes(1))
            with self.assertRaises(ValueError):
                load(root, pin)
        for bad in (
            dict(audit, quartets=479),
            dict(audit, ordered_pairs=1919),
            dict(audit, max_error=dict(audit["max_error"], future=0.000021)),
        ):
            with self.assertRaises(ValueError):
                _check(arrays, bad)
        arrays["bits"][0] = [1, 1]
        with self.assertRaises(ValueError):
            _check(arrays, audit)

    def test_full_reader_controls_on_five_views(self):
        import torch
        from equality_probe.run import model_for, signature
        from frozen_transfer.capture import _observe

        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        models = [model_for("P2").eval().requires_grad_(False) for _ in range(2)]
        start = signature(models[0])
        errors = dict(permutation=0.0, future=0.0, no_memory=0.0)
        samples = cases(identity()["inventories"])
        for i in (0, 5, 10, 255, 479):
            _, item = samples[i]
            raw, pooled, selected = _observe(*models, item, errors)
            self.assertEqual(raw.shape, (4, 2, 16, 16))
            self.assertEqual(pooled.shape, (4, 2, 16))
            self.assertEqual(len(selected), 4)
            self.assertFalse(raw.requires_grad or pooled.requires_grad)
        for model in models:
            self.assertEqual(signature(model), start)
            self.assertFalse(model.refiner._forward_hooks)
