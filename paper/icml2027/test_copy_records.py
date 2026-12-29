"""Reject drift in the second-reader tables before rendering."""

from pathlib import Path
from unittest import TestCase
import importlib.util
import tempfile

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("paper_copy_records", ROOT / "copy_records.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
SOURCE = ROOT.parents[1] / "results/icml2027"


class TestReaderRecords(TestCase):
    def test_render(self):
        rendered = r.verify(SOURCE)
        self.assertNotIn("@@", rendered)
        self.assertEqual(rendered.count(r"\begin{table}"), 2)

    def test_signature_scope(self):
        data = r.read(SOURCE)
        data["signature-gate"]["split"] = "development"
        with self.assertRaisesRegex(ValueError, "signature study scope"):
            r.build(data)

    def test_concentration(self):
        data = r.read(SOURCE)
        key = data["signature-gate"]["linked"]["accepted_by_support"]["lookup"]
        key["at_least_eight"]["accepted"] -= 1
        with self.assertRaisesRegex(ValueError, "signature outcome"):
            r.build(data)

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "screens").mkdir()
            for name in r.SOURCES:
                (folder / name).write_bytes((SOURCE / name).read_bytes())
            (folder / "screens/copy-support.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                r.read(folder)

    def test_wrong_inference_path(self):
        data = r.read(SOURCE)
        data["selector-text"]["source"]["beta"] = 0.4
        with self.assertRaisesRegex(ValueError, "unmatched"):
            r.build(data)

    def test_task_breakdown(self):
        data = r.read(SOURCE)
        data["selector-generation"]["results"]["linked"]["tasks"]["related"]["totals"]["wins"] -= 1
        with self.assertRaisesRegex(ValueError, "task outcome"):
            r.build(data)

    def test_nll(self):
        data = r.read(SOURCE)
        data["selector-text"]["results"]["4096"]["domains"]["english"]["no_support_penalty"] = 0.0
        with self.assertRaisesRegex(ValueError, "text accounting"):
            r.build(data)

    def test_scope(self):
        data = r.read(SOURCE)
        data["copy-support"]["eligible_for_nomination"] = True
        with self.assertRaisesRegex(ValueError, "training protocols"):
            r.build(data)

    def test_conflict_identity(self):
        data = r.read(SOURCE)
        data["copy-support"]["calibration_maxima"]["identical_conflict_sets"] = False
        with self.assertRaisesRegex(ValueError, "conflict accounting"):
            r.build(data)
