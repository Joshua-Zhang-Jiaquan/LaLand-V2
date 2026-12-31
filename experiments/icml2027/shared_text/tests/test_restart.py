from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from shared_text.restart import collect, read_prefix


class TestResume(unittest.TestCase):
    def test_safe_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "only"
            stream = StringIO()
            inputs = [(dict(slot=i), i) for i in range(16)]
            seen = []

            def compute(i):
                if i == 3 and not seen:
                    seen.append(i)
                    raise MemoryError
                seen.append(i) if i >= 4 else None
                return float(i + 1)

            with self.assertRaises(MemoryError), redirect_stderr(stream):
                collect(root, {}, inputs, compute, None)
            for pin in (None, "0" * 64):
                with self.assertRaises(ValueError):
                    read_prefix(root, pin)
            pin = stream.getvalue().strip().split("=")[-1]
            with self.assertRaises(ValueError):
                collect(root, {"model": 1}, inputs, None, pin)
            with self.assertRaises(ValueError):
                collect(root, {}, inputs, None, pin)
            with redirect_stderr(stream):
                vals, digest = collect(root, {}, inputs, compute, pin)
            self.assertEqual([v for _, v in vals], list(range(1, 17)))
            self.assertEqual(collect(root, {}, inputs, None, digest), (vals, digest))
            row = root / "row-01.json"
            row.write_bytes(row.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                read_prefix(root, digest)
