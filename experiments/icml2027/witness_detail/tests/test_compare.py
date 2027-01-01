"""Synthetic CPU v1 streams only. No worker, tensor library or stored artifacts."""

from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from witness_detail import compare

MAGIC = b"generated-device/f32le/v1\0"


def inventory(data, n, count):
    return dict(sha256=sha256(data).hexdigest(), tensors=n, elements=count)


def encode(items):
    # Construct the original framing independently, including rank-zero AdamW counters.
    body = bytearray(MAGIC + pack("<Q", len(items)))
    count = 0
    for name, values in items:
        raw = name.encode("utf-8")
        x = np.asarray(values, dtype="<f4")
        body.extend(pack("<QQ", len(raw), x.ndim))
        body.extend(raw)
        for dimension in x.shape:
            body.extend(pack("<Q", dimension))
        body.extend(x.tobytes())
        count += x.size
    return bytes(body), inventory(body, len(items), count)


def split(data):
    # Each next() reuses the previous storage, including across arbitrary framing boundaries.
    block = bytearray()
    for i in range(0, len(data), 7):
        block[:] = data[i : i + 7]
        yield memoryview(block)


def replay(before, after, category="local"):
    reference, pin = encode(before)
    current, observed = encode(after)
    return compare(
        BytesIO(reference), split(current), category=category, expected=pin, observed=observed
    )


class Compare(unittest.TestCase):
    @patch("witness_detail._CHUNK", 2)
    def test_failures_and_independent_metrics(self):
        first, worst = "synthetic.secret", "未公开"
        before = [(first, [0, -1, 0, 1, 0, 2, 0]), (worst, [500, 0, -0.0]), ("ok", [4])]
        after = [
            (first, [0, -1.002005, 1.1e-5, 1, 3e-5, 2, -3e-5]),
            (worst, [500.1, -1.1e-4, 0.0]),
            ("ok", [4]),
        ]
        report = replay(before, after)
        self.assertEqual(report.summary["first_failure"], first)
        self.assertEqual(report.summary["worst_failure"], worst)
        self.assertEqual(report.details[first]["first_failure"], 2)
        self.assertEqual(report.details[first]["worst_failure"], 4)
        self.assertEqual(report.details[first]["violations"], 3)
        self.assertEqual(
            report.details[first]["first_error"]["absolute"], float(np.float32(1.1e-5))
        )
        self.assertEqual(
            report.details[first]["worst_error"]["fraction"], float(np.float32(3e-5)) / 1e-5
        )
        self.assertEqual(report.details[worst]["first_failure"], 1)
        self.assertIsNone(report.details["ok"]["first_failure"])
        self.assertIsNone(report.details["ok"]["worst_error"])
        total = report.public()
        self.assertEqual(total["different_tensors"], 2)
        self.assertEqual(total["different_elements"], 7)
        self.assertEqual(total["failed_tensors"], 2)
        self.assertEqual(total["violations"], 4)
        self.assertFalse(total["exact"])
        self.assertFalse(total["passed"])
        self.assertEqual(total["category"], "local")
        self.assertNotEqual(total["first_failure"], total["worst_failure"])
        for key in ("first_failure", "worst_failure"):
            self.assertEqual(set(total[key]), {"kind", "tensor_id"})
            self.assertEqual(total[key]["kind"], "gradient")
        public = json.dumps(total, ensure_ascii=False, allow_nan=False)
        for secret in (first, worst, "offset", "index", "sha256", report.comparison["sha256"]):
            self.assertNotIn(secret, public)
        # Scalar oracle uses the actual FP32 payload, before conversion to Python floats.
        a, b = [[float(np.float32(v)) for _, row in data for v in row] for data in (before, after)]
        error = [abs(x - y) for x, y in zip(a, b)]
        largest = max(e / (0.002 * abs(x) + 1e-5) for x, e in zip(a, error))
        self.assertEqual(total["max_abs"], max(error))
        self.assertEqual(total["max_fraction"], largest)
        for key, values in (("reference_l2", a), ("current_l2", b), ("error_l2", error)):
            self.assertAlmostEqual(total[key], math.hypot(*values), places=11)
        self.assertAlmostEqual(total["relative_l2"], math.hypot(*error) / math.hypot(*a))
        self.assertNotIn(first, repr(report))

    def test_byte_exactness_tolerance_and_sign(self):
        for value, passed in [(-1.002005, True), (-1.002011, False)]:
            r = replay([("x", -1)], [("x", value)], "preclip")
            self.assertIs(r.comparison["passed"], passed)
            self.assertEqual(r.summary["relative_l2"], abs(float(np.float32(value)) + 1))
        for current, exact in [(0.0, True), (-0.0, False)]:
            r = replay([("x", 0)], [("x", current)], "clipped")
            self.assertIs(r.comparison["exact"], exact)
            self.assertTrue(r.comparison["passed"])
            self.assertEqual(r.details["x"]["different_elements"], int(not exact))
            self.assertEqual(r.public()["relative_l2"], 0.0)
            self.assertIsNone(r.public()["worst_failure"])
        zero = replay([("x", 0)], [("x", 1)])
        self.assertIsNone(zero.public()["relative_l2"])
        maximum = float(np.finfo(np.float32).max)
        x = replay([("x", maximum)], [("x", -maximum)])
        self.assertEqual(x.public()["error_l2"], 2 * maximum)
        self.assertEqual(x.public()["relative_l2"], 2)
        json.dumps(x.public(), allow_nan=False)

    def test_inventory_categories(self):
        weights = [("parameter/p", [1, 2]), ("buffer/b", 3)]
        altered = [("parameter/p", [1, 3]), ("buffer/b", 3)]
        tag = replay(weights, altered, "weights").public()["first_failure"]
        self.assertEqual(tag["kind"], "parameter")
        self.assertEqual(
            tag["tensor_id"], replay([("p", 1)], [("p", 2)]).public()["first_failure"]["tensor_id"]
        )
        moments = [("exp_avg/p", [0]), ("exp_avg_sq/p", [0]), ("step/p", 1)]
        result = replay(moments, moments[:-1] + [("step/p", 2)], "moments")
        self.assertEqual(result.public()["first_failure"]["kind"], "step")
        for category, rows in (
            ("other", weights),
            ("local", weights),
            ("weights", moments),
            ("weights", [("p", 0)]),
            ("moments", moments[:2]),
            ("moments", moments[::-1]),
            ("moments", moments[:-1] + [("step/p", [1])]),
            ("moments", moments[:-1] + [("step/b", 1)]),
            ("moments", [("exp_avg/p", 0)] + moments[1:]),
        ):
            with self.assertRaises(ValueError):
                replay(rows, rows, category)

    def test_native_comparison_and_streams(self):
        a, first = encode([("x", [1, 0])])
        b, second = encode([("x", [1, 0.5])])
        native = dict(
            second,
            reference=first["sha256"],
            max_abs=0.5,
            max_fraction=0.5 / 1e-5,
            passed=False,
            exact=False,
        )

        class Short(BytesIO):
            def read(self, n):
                return super().read(min(n, 3))

        left = Short(a)
        pieces = [(False, b[:-8]), (True, np.frombuffer(b[-8:], dtype="<f4"))]
        r = compare(
            left,
            (part for _, part in pieces),
            category="local",
            expected=first["sha256"],
            observed=native,
        )
        self.assertFalse(left.closed)
        self.assertEqual(r.comparison, native)
        for fields in (
            dict(max_abs=1.0),
            dict(exact=0),
            dict(passed=True),
            dict(reference="0" * 64),
            dict(extra=None),
            dict(sha256="0" * 64),
            dict(tensors=True),
            dict(elements=3),
        ):
            with self.assertRaises(ValueError):
                compare(a, b, category="local", expected=first, observed=dict(native, **fields))
        for expected in (None, "", "A" * 64, "0" * 64, dict(first, tensors=True)):
            with self.assertRaises(ValueError):
                compare(a, b, category="local", expected=expected, observed=second)
        for data in ([b, b""], [b"short"], [b, b"extra"], [None], [1]):
            with self.assertRaises(ValueError):
                compare(a, data, category="local", expected=first, observed=second)

    @patch("witness_detail._CHUNK", 16)
    def test_bounded_transfer(self):
        class Bounded(BytesIO):
            def read(self, n):
                if not 0 < n <= 64:
                    raise AssertionError("unexpected read size")
                return super().read(n)

        x = np.zeros(2049, dtype="<f4")
        raw, expected = encode([("x", x)])
        x[16] = x[1024] = 0.001
        x[-1] = -0.002
        current, observed = encode([("x", x)])
        # Split on a non-element boundary and supply one payload much larger than the limit.
        result = compare(
            Bounded(raw),
            (current[:-x.nbytes + 1], memoryview(current)[-x.nbytes + 1 :]),
            category="preclip",
            expected=expected,
            observed=observed,
        )
        self.assertEqual(result.details["x"]["first_failure"], 16)
        self.assertEqual(result.details["x"]["worst_failure"], 2048)
        self.assertEqual(result.public()["violations"], 3)
        self.assertEqual(result.summary["elements"], x.size)

    def test_framing_and_corruption(self):
        x = [("x", [1, 2]), ("y", [2])]
        for malformed in (
            x[::-1],
            [("z", [1, 2]), x[1]],
            [("x", [[1, 2]]), x[1]],
            [("x", [float("nan"), 0]), x[1]],
            [("x", [0, float("inf")]), x[1]],
        ):
            with self.assertRaises(ValueError):
                replay(x, malformed)
        for both in ([("duplicate", 1)] * 2, [("", 1)], [("x", [0]), ("y", [])]):
            with self.assertRaises(ValueError):
                replay(both, both)
        good, pin = encode([("x", [1])])
        head = MAGIC + pack("<Q", 1)
        for raw in (
            good[:-1],
            good + b"x",
            b"*" + good[1:],
            MAGIC + pack("<Q", 2) + good[len(head) :],
            head + pack("<QQ", 2**60, 1),
            head + pack("<QQ", 2, 1000),
            head + pack("<QQ", 1, 1) + b"x" + pack("<Q", 2**60),
            head + pack("<QQ", 1, 1) + b"\xff" + pack("<Qf", 1, 0.0),
        ):
            # Recompute both pins so the structural check must reject these independently.
            changed = inventory(raw, 1, 1)
            with self.assertRaises(ValueError):
                compare(raw, raw, category="local", expected=changed, observed=changed)
        # An early tolerance failure cannot mask later digest corruption on either side.
        damaged = good[:-4] + pack("<f", 2)
        for left, right in ((good, damaged), (damaged, good)):
            with self.assertRaisesRegex(ValueError, "digest"):
                compare(left, right, category="local", expected=pin, observed=pin)

    def test_private_paths(self):
        raw, meta = encode([("x", [1, 2])])
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            parent = Path(tmp)
            path = parent / "generated"
            path.write_bytes(raw)
            path.chmod(0o400)
            opts = dict(category="clipped", expected=meta, observed=meta)
            self.assertTrue(compare(path, path, **opts).comparison["passed"])
            alias = parent / "link"
            alias.symlink_to(path)
            with self.assertRaises(OSError):
                compare(path, alias, **opts)
            alias.unlink()
            alias.symlink_to(parent, target_is_directory=True)
            with self.assertRaises(OSError):
                compare(alias / path.name, path, **opts)
            alias.unlink()
            path.chmod(0o644)
            with self.assertRaises(ValueError):
                compare(path, raw, **opts)
            path.chmod(0o600)
            os.link(path, alias)
            with self.assertRaises(ValueError):
                compare(raw, path, **opts)
            alias.unlink()
            parent.chmod(0o755)
            with self.assertRaises(ValueError):
                compare(raw, path, **opts)
