"""Aggregate arithmetic, custody and corruption checks without ML dependencies."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from read_factorial import table


class Tables(TestCase):
    def test_identity(self):
        # Basis vectors cover all four coefficients, including cancellation.
        for i in range(4):
            a, q, d = table.factorial(*(float(i == j) for j in range(4)))
            self.assertEqual(a, (-0.5, -0.5, 0.5, 0.5)[i])
            self.assertEqual(q, (-0.5, 0.5, -0.5, 0.5)[i])
            self.assertEqual(d, (0, -1, 1, 0)[i])

    def test_replay(self):
        rows, _, _ = table.endpoint(11650, *table.PINS[11650])
        for x, y in zip(rows["latest"], (0.15, 0.1, 0.05, -0.125, 0.225, 0.15, -0.05)):
            self.assertAlmostEqual(x, y)
        self.assertAlmostEqual(rows["nll_full"][2], -0.23059755563735962)
        self.assertAlmostEqual(rows["gain"][2], -0.016715824604034424)
        published = Path(table.__file__).with_name("TABLES.md").read_text()
        self.assertEqual(table.render(), published)
        self.assertIn("+27.5 points", published)

    def test_10b_endpoint_and_explicit_hashes(self):
        win, paired = table.PINS[11778]
        rows, _, _ = table.endpoint(11778, win, paired)
        for x, y in zip(rows["latest"], (.175, .075, .1, -.05, .25, .2, .0)):
            self.assertAlmostEqual(x, y)
        self.assertAlmostEqual(rows["nll_full"][2], -0.2438729286193846)
        self.assertEqual(table.render(win, paired), table.render())
        with self.assertRaises(ValueError):
            table.render(*table.PINS[11650])
        with self.assertRaises(ValueError):
            table.render(paired, win)

    def test_requires_independent_pins(self):
        win, paired = table.PINS[11650]
        for args in ((win, None), (None, paired), (paired, paired), ("?" * 64, win)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                table.render(*args)
        with self.assertRaises(ValueError):
            table.endpoint(11650, paired, win)

    def test_drift(self):
        original = table.read

        def corrupted(path, pin):
            data = original(path, pin)
            if path.startswith("within_width/"):
                change(data)
            return data

        for change in (
            lambda u: u["cases"].update(injected="changed"),
            lambda u: u["sources"]["end"]["readers"]["H2"].update(checkpoint="changed"),
            lambda u: u["bootstrap"].update(draws=1),
            lambda u: u["results"]["revision"]["latest"]["readers"]["F1"]["end"].update(
                mean=1.0
            ),
            lambda u: u["results"]["revision"]["latest"]["contrasts"]["H1_vs_F2"][
                "end"
            ].update(ci95=[0.1, -0.1]),
            lambda u: u["results"]["constructed"]["gain"]["contrasts"]["H1_vs_F2"][
                "end"
            ].update(ci95=[0.0, 1.0]),
        ):
            with patch.object(table, "read", corrupted), self.assertRaises(ValueError):
                table.endpoint(11650, *table.PINS[11650])
