"""Only public aggregate checks here. Synthetic case tests are in test_metrics."""

from copy import deepcopy
from unittest import TestCase

from reader_interaction.checks import PINS, read, validate
from reader_interaction.table import FINGERPRINTS, render, verified


class TestPublic(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read("reader_interaction/evidence/step-11650.json", FINGERPRINTS[11650])

    def test_complete_report(self):
        rendered = render(verified())
        self.assertEqual(rendered.count("](evidence/step-"), len(FINGERPRINTS) * 8)
        self.assertIn("-0.10000 [-0.12153, -0.07847]", rendered)

    def test_visible_columns(self):
        printed = render(verified()).splitlines()
        labels = ("Flat", "H/L", "Interaction", "Architecture", "Query")
        self.assertEqual(sum(" | ".join(labels) in line for line in printed), 3)
        # Match displayed column order to fields independently of insertion order.
        keys = ["flat", "hierarchy", "interaction", "architecture", "query"]
        lines = [line for line in printed if "evidence/step-11650.json" in line]
        self.assertEqual(len(lines), 8)
        original = self.data["results"]["ordinary"]["outcomes"]["full"]
        cells = [s.strip() for s in lines[1].strip("|").split("|")]
        self.assertEqual(cells[1], "Full")
        for key, cell in zip(keys, cells[2:], strict=True):
            self.assertEqual(cell.split(" ")[0], f"{original[key]['mean']:+.5f}")

    def test_tampering(self):
        for field in ("mean", "by_domain", "sd", "ci95", "simultaneous95"):
            d = deepcopy(self.data)
            r = d["results"]["constructed"]["outcomes"]["gain"]["hierarchy"]
            if field == "by_domain":
                r[field]["english"] -= 0.1
                r[field]["chinese"] += 0.1
            elif field.endswith("95"):
                r[field][0] -= 0.1
            else:
                r[field] += 0.1
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(d, 11650, *PINS[11650])

    def test_wrong_reader(self):
        for key in ("sources", "cases", "implementation", "bootstrap"):
            wrong = deepcopy(self.data)
            wrong[key].clear()
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(wrong, 11650, *PINS[11650])

    def test_missing_panel(self):
        wrong = deepcopy(self.data)
        del wrong["results"]["revision"]
        with self.assertRaises(ValueError):
            validate(wrong, 11650, *PINS[11650])
