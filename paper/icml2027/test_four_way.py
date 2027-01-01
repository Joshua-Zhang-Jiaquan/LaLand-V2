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
        if source[0] == 11650:
            for detail in ("8.926B", "3.6874", "0.01436", "+0.341", "35/5", "13,516"):
                self.assertIn(detail, text)

    def test_mutated_prediction_is_refused(self):
        n, pins, data = copy.deepcopy(main.records())
        window = data[main.stage.files(n)[0]]
        window["results"]["constructed"]["metrics"]["nll"]["H2_gain"]["mean"] += 0.02
        with self.assertRaises(ValueError):
            main.render((n, pins, data))
