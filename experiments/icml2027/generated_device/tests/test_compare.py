"""Small generated CPU witnesses only."""

from collections import OrderedDict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from generated_device.compare import compare, fingerprint, save


class Witness(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.path = self.root / "witness"
        self.items = OrderedDict(
            m=torch.nn.Parameter(torch.tensor([[1.25, -0.0], [-2.0, 3.0]])),
            step=torch.tensor(2.0),
        )

    def test_canonical_bytes_and_scalar_count(self):
        raw = (
            b"generated-device/f32le/v1\x00"
            + pack("<Q", 2)
            + pack("<QQ", 1, 2)
            + b"m"
            + pack("<QQ", 2, 2)
            + pack("<4f", 1.25, -0.0, -2.0, 3.0)
            + pack("<QQ", 4, 0)
            + b"step"
            + pack("<f", 2.0)
        )
        pin = sha256(raw).hexdigest()
        expected = dict(sha256=pin, elements=5, tensors=2)
        self.assertEqual(fingerprint(self.items), expected)
        self.assertEqual(save(str(self.path), self.items), expected)
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.path.chmod(0o400)
        result = compare(self.path, self.items, expected=pin)
        self.assertEqual(
            result,
            dict(expected, reference=pin, exact=True, max_abs=0.0, max_fraction=0.0, passed=True),
        )
        json.dumps(result, allow_nan=False)
        self.assertIsNone(self.items["m"].grad)

    def test_inventory_order_and_shapes(self):
        pin = save(self.path, self.items)["sha256"]
        matrix = self.items["m"]
        for changed in (
            dict(reversed(list(self.items.items()))),
            dict(self.items, step=self.items["step"].view(1)),
            dict(self.items, m=matrix.flatten()),
            dict(self.items, extra=torch.zeros(1)),
            {"n": matrix, "step": self.items["step"]},
            {"m": matrix},
        ):
            self.assertNotEqual(pin, fingerprint(changed)["sha256"])
            with self.assertRaises(ValueError):
                compare(self.path, changed, expected=pin)

    def test_signed_zero(self):
        pin = save(self.path, self.items)["sha256"]
        changed = dict(self.items, m=self.items["m"].detach().clone())
        changed["m"][0, 1] = 0.0
        result = compare(self.path, changed, expected=pin)
        self.assertNotEqual(pin, result["sha256"])
        self.assertFalse(result["exact"])
        self.assertTrue(result["passed"])
        self.assertEqual((result["max_abs"], result["max_fraction"]), (0.0, 0.0))

    def test_additive_limit_uses_reference(self):
        before = torch.tensor([-1.0, 0.0])
        pin = save(self.path, {"x": before})["sha256"]
        # 0.002005 exceeds a max(atol, rtol) rule. 0.002011 passes a rule
        # using the changed magnitude in place of the reference magnitude.
        for first, second, passed in (
            (-1.002005, 0.000009, True),
            (-1.002011, 0.0, False),
            (-1.0, -0.0000101, False),
        ):
            after = torch.tensor([first, second])
            result = compare(self.path, {"x": after}, expected=pin)
            a, b = after.tolist()
            self.assertIs(result["passed"], passed)
            self.assertAlmostEqual(result["max_abs"], max(abs(a + 1), abs(b)), places=14)
            self.assertAlmostEqual(
                result["max_fraction"], max(abs(a + 1) / 0.00201, abs(b) / 1e-5), places=14
            )

    def test_extreme_finite_values(self):
        top = torch.finfo(torch.float32).max
        pin = save(self.path, {"x": torch.tensor([top, 0.0])})["sha256"]
        result = compare(self.path, {"x": torch.tensor([-top, top])}, expected=pin)
        self.assertFalse(result["passed"])
        self.assertEqual(result["max_abs"], 2 * top)
        self.assertTrue(math.isfinite(result["max_fraction"]))
        json.dumps(result, allow_nan=False)

    def test_reject_invalid_values_and_clean_partial_write(self):
        for bad in (
            torch.ones(2, dtype=torch.float64),
            torch.ones(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.bfloat16),
            torch.empty(0),
            torch.arange(6.0).reshape(2, 3).T,
            torch.tensor(float("inf")),
            torch.tensor(float("nan")),
            "wrong",
        ):
            with self.assertRaises(ValueError):
                save(self.path, dict(self.items, last=bad))
            self.assertFalse(self.path.exists())
        for bad in ({}, None, [], {"": torch.tensor(0.0)}, {1: torch.tensor(0.0)}):
            with self.assertRaises(ValueError):
                fingerprint(bad)
        with patch("generated_device.compare.os.fsync", side_effect=OSError("short write")):
            with self.assertRaises(OSError):
                save(self.path, self.items)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_pin_and_structural_corruption(self):
        pin = save(self.path, self.items)["sha256"]
        with self.assertRaises(TypeError):
            compare(self.path, self.items)
        for bad in (None, "", 1, "A" * 64, "0" * 64, pin + "1"):
            with self.assertRaises(ValueError):
                compare(self.path, self.items, expected=bad)
        raw = self.path.read_bytes()
        for changed in (
            raw[:-1],
            raw + b"x",
            b"!" + raw[1:],
            raw[:-4] + pack("<f", float("nan")),
        ):
            self.path.write_bytes(changed)
            with self.assertRaises(ValueError):
                compare(self.path, self.items, expected=sha256(changed).hexdigest())
        self.path.write_bytes(raw[:-4] + pack("<f", 2.000001))
        with self.assertRaisesRegex(ValueError, "digest"):
            compare(self.path, self.items, expected=pin)

    def test_cross_chunk_and_late_corruption(self):
        values = torch.arange(14.0).view(2, 7)
        baseline = {"x": values}
        expected = fingerprint(baseline)
        with patch("generated_device.compare._CHUNK", 3):
            self.assertEqual(save(self.path, baseline), expected)
            trial = values.clone()
            trial[0, 0] = 0.1
            trial[-1, -1] += 1
            digest = expected["sha256"]
            result = compare(self.path, {"x": trial}, expected=digest)
            self.assertEqual(result["sha256"], fingerprint({"x": trial})["sha256"])
            self.assertEqual(result["max_abs"], 1.0)
            self.assertAlmostEqual(result["max_fraction"], trial[0, 0].item() / 1e-5)
            self.assertFalse(result["passed"])
            raw = bytearray(self.path.read_bytes())
            raw[-4] ^= 1
            self.path.write_bytes(raw)
            # A numerical failure in the first chunk must not hide a late bad pin.
            with self.assertRaisesRegex(ValueError, "digest"):
                compare(self.path, {"x": trial}, expected=digest)

    def test_private_storage_and_nonreplacement(self):
        pin = save(self.path, self.items)["sha256"]
        original = self.path.read_bytes()
        alias = self.root / "link"
        alias.symlink_to(self.path)
        for path in (self.path, alias):
            with self.assertRaises(FileExistsError):
                save(path, self.items)
        self.assertEqual(self.path.read_bytes(), original)
        with self.assertRaises(OSError):
            compare(alias, self.items, expected=pin)
        dangling = self.root / "dangling"
        target = self.root / "absent"
        dangling.symlink_to(target)
        with self.assertRaises(FileExistsError):
            save(dangling, self.items)
        self.assertFalse(target.exists())
        real = self.root / "real"
        real.mkdir(mode=0o700)
        directory = self.root / "alias"
        directory.symlink_to(real, target_is_directory=True)
        with self.assertRaises(OSError):
            save(directory / "file", self.items)
        self.assertEqual(list(real.iterdir()), [])
        real.chmod(0o755)
        with self.assertRaises(ValueError):
            save(real / "file", self.items)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            compare(self.path, self.items, expected=pin)
        self.path.chmod(0o600)
        os.link(self.path, self.root / "hard")
        with self.assertRaises(ValueError):
            compare(self.path, self.items, expected=pin)
