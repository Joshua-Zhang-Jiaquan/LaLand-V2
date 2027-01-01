"""Check that the primary table comes from the same verified observations as the appendix."""

import copy
import unittest

import four_way as main
from verify import inventory


class FourWay(unittest.TestCase):
    def test_table(self):
        source = main.records()
        text = main.render(source)
        self.assertEqual(inventory(text), (1, 4))
        self.assertEqual((main.ROOT / "results/four_way.tex").read_text(), text)
        if source[0] == 11778:
            for detail in ("10B", "3.6756", "0.01506", "+0.419", "37/3",
                           "275,660", "Only 108 tokens", "1.298", "0.564"):
                self.assertIn(detail, text)
        if source[0] == 11650:
            for detail in ("8.926B", "3.6874", "0.01436", "+0.341", "35/5", "13,516"):
                self.assertIn(detail, text)

    def test_distance_and_literal_binding(self):
        data = main.records()
        for edit in (
            lambda r: r["distances"].update(latest=109),
            lambda r: r["scores"]["4096"]["all"].update(latest=39),
            lambda r: r["scores"]["524288"]["english"].update(skip_exact=True),
            lambda r: r["windows"].update({"11778": r["windows"]["11770"]}),
        ):
            sample = main.lookup_archives()
            edit(sample["literal_control/audit.json"])
            with self.assertRaises(ValueError):
                main.revision_distance(data, sample)

    def test_mutated_prediction_is_refused(self):
        n, pins, data = copy.deepcopy(main.records())
        window = data[main.stage.files(n)[0]]
        window["results"]["constructed"]["metrics"]["nll"]["H2_gain"]["mean"] += 0.02
        with self.assertRaises(ValueError):
            main.render((n, pins, data))
