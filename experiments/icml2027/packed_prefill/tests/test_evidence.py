"""Check both sets of operator measurements directly against the frozen geometry."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

from packed_prefill.layout import estimate


def packet(name, pin):
    raw = (Path(__file__).parents[1] / name).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("receipt mismatch")
    return json.loads(raw)


class OperationsCheck(unittest.TestCase):
    def setUp(self):
        self.pin = "1c6346193bf6a75aa950d2600c9f78a42676795ab9785185fc1020f04e377637"
        self.ops = packet("operations.json", self.pin)
        self.extra = packet(
            "singletons.json", "469c25766f33882fd727be72bcedace89f1fb3fa3bcb57cdae3266efcd3cd523"
        )

    def test_scope(self):
        self.assertEqual(self.extra["reference"], self.pin)
        self.assertEqual(self.ops["torch"], self.extra["torch"])
        for d in (self.ops, self.extra):
            self.assertIs(d["approved"], False)
            self.assertIs(d["synthetic"], True)
            self.assertEqual(d["device"], "cpu")
            grid = {(r["batch"], r["span"], r["bf16"]) for r in d["rows"]}
            self.assertEqual(len(d["rows"]), 20)
            self.assertEqual(
                grid,
                {
                    (b, n, bf16)
                    for b, n in (
                        [(1, n) for n in (32, 4096, 4128, 8192, 8256, 12288, 16128, 16384)]
                        + [(2, 8256), (8, 4128)]
                    )
                    for bf16 in (False, True)
                },
            )

    def test_operations(self):
        for o, a in zip(self.ops["rows"], self.extra["rows"], strict=True):
            for k in ("batch", "span", "bf16", "state"):
                self.assertEqual(o[k], a[k])
            n, b, t = o["span"], o["batch"], 2 if o["bf16"] else 4
            # The short grid admits zero, one or three full dyadic merges per field.
            q, r = divmod(n, 4096)
            single = (q % 2) * 4096 + r
            pieces = q + int(r > 0)
            merges = q // 2 + q // 4
            native = o["native_ops"]
            self.assertEqual(native.get("archive_cat", 0), merges * 3)
            self.assertEqual(native["old_cat"], pieces)
            self.assertEqual(native.get("index_clone", 0), pieces - 1)
            self.assertEqual(o["packed_ops"], {"archive_copy": pieces * 3})
            alone = q % 2 + int(r > 0)
            self.assertEqual(a["compact_copy_ops"], pieces * 3 - alone * 2)
            self.assertEqual(a["native_copy_ops"], (pieces - alone) * 3)
            self.assertEqual(a["native_storage"] - a["compact_storage"], single * b * 2 * 8 * t)
            self.assertEqual(a["compact_storage"], b * n * (32 * t + 4))
            self.assertEqual(a["compact_savings"] - a["copy_savings"], single * b * (16 * t + 4))
            self.assertEqual(a["native_savings"] - a["compact_savings"], single * b * 16 * t)
            for mode in ("copy", "compact", "native"):
                result = estimate(n, b, 2, 8, t, single=mode)
                self.assertEqual(result["net_copy_bytes_saved"], a[mode + "_savings"])
                if mode == "copy":
                    for k, v in o["observed"].items():
                        self.assertEqual(v, result[k])

    def test_negative_result(self):
        for precision, values in [
            (True, (-128, 16, 144, 272, 400)),
            (False, (-384, -112, 144, 528, 784)),
        ]:
            (r,) = [x for x in self.extra["rows"] if x["span"] == 4096 and x["bf16"] == precision]
            for name, value in zip(
                (
                    "copy_savings",
                    "compact_savings",
                    "native_savings",
                    "compact_storage",
                    "native_storage",
                ),
                values,
                strict=True,
            ):
                self.assertEqual(r[name], value * 1024)
