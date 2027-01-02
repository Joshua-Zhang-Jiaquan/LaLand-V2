import json
import unittest

from sketch_local import viewer


class Viewer(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((viewer.HERE / "result.json").read_bytes())

    def test_page(self):
        page = viewer.page(self.data)
        self.assertEqual(page.count("<section "), 5)
        self.assertEqual(page.count('type="radio"'), 5)
        self.assertEqual(page.count('td class="chart"'), 60)
        self.assertIn("7,597", page)
        self.assertIn("2.96954", page)
        self.assertNotIn("<script", page)

    def test_cross_identity(self):
        self.data["panel_digest"] = "0" * 64
        with self.assertRaises(ValueError):
            viewer.audit(self.data)

    def test_prerequisite(self):
        self.data["binding"]["records"] = "0" * 64
        with self.assertRaises(ValueError):
            viewer.audit(self.data)

    def test_width_limit(self):
        self.data["work"]["paths"]["GS"]["max_width"] = 144
        with self.assertRaises(ValueError):
            viewer.audit(self.data)

    def test_independent(self):
        self.data["independent"]["critical"] = 1.
        with self.assertRaises(ValueError):
            viewer.audit(self.data)
