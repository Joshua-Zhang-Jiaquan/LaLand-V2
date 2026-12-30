import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import precision_records as p


class TestPrecision(unittest.TestCase):
    def test_text(self):
        tex = p.verify()
        for k in ("47 synthetic", "10^{-4}", "10^{-8}", "1.859 and 1.815", "1.99", "32,768"):
            self.assertIn(k, tex)
        self.assertNotIn("@", tex)
        self.assertNotIn("github.com", tex)

    def test_digest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for k in p.SOURCES:
                (root / k).write_bytes((p.EVIDENCE / k).read_bytes())
            self.assertEqual(p.read(), p.read(root))
            for k in p.SOURCES:
                (root / k).write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    p.read(root)
                (root / k).write_bytes((p.EVIDENCE / k).read_bytes())

    def test_failures(self):
        for edit in (
            lambda r: r["scalar.json"].update(hardware_qualified=True),
            lambda r: r["scalar.json"]["rows"][-1].update(pages=4096),
            lambda r: r["stress.json"]["cases"][0]["single"]["fp32_pages"].update(
                mass_max_rel=5e-6
            ),
            lambda r: r["stress.json"].update(final_read_only=False),
            lambda r: r["stress.json"]["cases"][0]["seeds"].pop(),
            lambda r: r["timing-a.json"]["cases"][0].update(cut=1),
            lambda r: r["timing-b.json"]["cases"][1]["arms"]["pages"].update(median_ns=1),
            lambda r: r["timing-a.json"]["cases"][1]["arms"]["native"].update(retained_bytes=0),
        ):
            data = p.read()
            edit(data)
            with self.assertRaises(ValueError):
                p.output(data)
