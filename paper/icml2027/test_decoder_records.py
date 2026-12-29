"""Offline paper checks using public aggregate measurements and altered copies."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import decoder_records as records


class TestDecoderRecords(unittest.TestCase):
    def setUp(self):
        self.data, self.pins = records.inputs()
        self.factorial = self.data["factorial-hl.json"]
        self.prefix = self.data["prefix-order.json"]["entries"]

    def rejects(self, message):
        with self.assertRaisesRegex(ValueError, message):
            records.render(self.data, self.pins)

    def test_clean_render_and_stale_output(self):
        result = records.render(self.data, self.pins)
        self.assertEqual(result, records.render(*records.inputs()))
        self.assertIn("-13 [-19, -7]", result["decoder.tex"])
        self.assertIn("10.16 [1.95, 17.77]", result["decoder_detail.tex"])
        self.assertIn("2,560 fewer", result["decoder_detail.tex"])
        self.assertEqual(result["decoder_detail.tex"].count(r"\begin{table}"), 2)
        self.assertNotRegex("".join(result.values()), r"@[A-Z]+@")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, text in result.items():
                (folder / name).write_text(text)
            records.verify(path=folder)
            (folder / "decoder.tex").write_text(result["decoder.tex"].replace("-13", "-14"))
            with self.assertRaisesRegex(ValueError, "stale decoder"):
                records.verify(path=folder)

    def test_unfinished_factorial(self):
        self.factorial["members"].pop()
        self.rejects("factorial design")

    def test_additional_factor_requires_new_protocol(self):
        self.factorial["axes"].insert(0, "flat")
        self.rejects("factorial design")

    def test_changed_interaction_direction(self):
        self.factorial["coefficients"]["ar:loop"] = [-1, 1, 1, -1]
        self.rejects("factorial design")

    def test_changed_interaction_inside_interval(self):
        self.factorial["steps"]["512"]["exact"]["ar:loop"]["estimate"] += 1 / 512
        self.rejects("paired estimate")

    def test_marginal_interval(self):
        self.factorial["steps"]["alarm"]["long_nll"]["ar-25-17"]["ci95"][0] -= 0.01
        self.rejects("simple contrast")

    def test_alarm_checkpoint(self):
        self.factorial["members"][0]["first_clock"]["hours"] = 1.03
        self.rejects("trajectory source or clock")

    def test_exit_vs_scheduler(self):
        cost = self.data["timing-hl.json"]["records"][2]
        cost["trainer_gpu_hours"] = cost["scheduler_gpu_hours"]
        self.rejects("clock mismatch")

    def test_depth_price(self):
        price = self.data["state-clocks.json"]["arms"]["s31-one-s42"]
        price["post_update"] = price["through_exit"]
        self.rejects("depth prices")

    def test_initialization(self):
        self.data[records.state.INITIAL]["arms"]["26"]["fingerprint"] = ""
        self.rejects("initial weights")

    def test_trainable_scalars(self):
        self.data[records.ARMS[25]]["trainable"] += 2560
        self.rejects("unmatched recipes")

    def test_denominator(self):
        self.data[records.ARMS[26]]["intervals"][-1]["development"]["linked"]["overall"][
            "queries"
        ] = 511
        self.rejects("unmatched answers")

    def test_swapped_checkpoint(self):
        self.prefix[1]["identity"], self.prefix[2]["identity"] = (
            self.prefix[2]["identity"],
            self.prefix[1]["identity"],
        )
        self.rejects("native prefix replay")

    def test_wrong_prefix_panel(self):
        self.prefix[1]["results"]["panel_records"] = "a" * 64
        self.rejects("native prefix replay")

    def test_untrained_depth(self):
        self.prefix[0]["results"]["extrapolate"] = True
        self.rejects("native prefix replay")

    def test_full_vs_shuffled(self):
        natural = self.prefix[2]["results"]["native"]["natural"]["overall"]["metrics"]
        natural["full_nll"] = natural["shuffled_nll"]
        self.rejects("paired estimate")

    def test_remote_subset_only(self):
        controlled = self.prefix[3]["results"]["native"]["controlled"]
        controlled["remote"] = controlled["all"]
        self.rejects("panel denominator")

    def test_generation_vs_teacher_forcing(self):
        remote = self.prefix[0]["results"]["native"]["controlled"]["remote"]
        remote["overall"]["metrics"]["net_exact"]["estimate"] += 1 / 32
        self.rejects("paired estimate")


if __name__ == "__main__":
    unittest.main()
