"""Reject misaligned reference records before a trained-versus-frozen comparison."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from relay_pair.ingest import READERS, PARENT, parent_delta, read_row, verify_base, REFERENCE, PIN


class TestPairInput(unittest.TestCase):
    def test_reference_identity(self):
        raw = REFERENCE.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), PIN)
        with self.assertRaises(ValueError):
            verify_base(json.loads(raw), np.zeros((64, 16384), dtype=np.uint32))

    def test_bound_row(self):
        doc = np.arange(16384, dtype=np.uint32)
        data = {}
        for name in (*READERS, "native", "lookup4"):
            data[name + ".nll"] = np.ones(256)
            data[name + ".hit"] = np.arange(256) < 128
        buf = BytesIO()
        np.savez(buf, **data)
        blob = buf.getvalue()
        meta = dict(measurement="a", adapter="b")
        note = dict(measure="a", adapter="b", score=sha256(blob).hexdigest(), index=3,
                    net=PARENT, cut=sha256(doc.tobytes()).hexdigest())
        raw = json.dumps(note)
        with TemporaryDirectory() as d:
            f = Path(d) / "scores.npz"
            f.write_bytes(blob)
            a = read_row(raw, f, doc, meta, 3)
            self.assertEqual(a, {k: (1., .5) for k in (*READERS, "native")})
            b = read_row(raw, f, doc, meta, 3, tokens=True)
            self.assertEqual(int(b["lookup4"][1].sum()), 128)
            with self.assertRaises(ValueError):
                read_row(raw, f, doc[::-1], meta, 3)
            with self.assertRaises(ValueError):
                read_row(raw, f, doc, meta, 4)
            f.write_bytes(blob + b"x")
            with self.assertRaises(ValueError):
                read_row(raw, f, doc, meta, 3)

    def test_initial_delta(self):
        base = np.zeros((64, 2))
        x = np.zeros((64, 8))
        x[:, 5] = .5
        x[:, 0] = 2.
        base[0, 0] = 3.
        y = parent_delta(x, base)
        self.assertEqual(y["loss"]["maximum_absolute"], 2.)
        self.assertEqual(y["loss"]["mean"], 2. - 3./64.)
        self.assertEqual(y["accuracy_pp"]["mean_absolute"], 50.)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            parent_delta(x, base)


if __name__ == "__main__":
    unittest.main()
