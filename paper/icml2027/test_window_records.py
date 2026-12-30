"""Regression checks for the autoregressive control table and reach argument."""

from copy import deepcopy
import unittest

from verify import inventory
import window_records as window


class TestWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = window.load()

    def test_render_and_inventory(self):
        window.verify()
        self.assertEqual(inventory(window.TEX.read_text()), (1, 4))

    def test_shared_lexical_arm(self):
        data = deepcopy(self.records)
        data["ar-control-35.json"]["runs"]["30"]["exact"] -= 1 / 512
        with self.assertRaises(ValueError):
            window.render(data)

    def test_control_answer_counts(self):
        data = deepcopy(self.records)
        data["ar-control-35.json"]["runs"]["35"]["exact"] = 1 / 512
        with self.assertRaises(ValueError):
            window.render(data)

    def test_profile_swapped(self):
        data = deepcopy(self.records)
        data["attention-34-35.json"]["window"]["measured_positions_per_second"] *= 2
        with self.assertRaises(ValueError):
            window.render(data)

    def test_contrast(self):
        data = deepcopy(self.records)
        data["ar-control-35.json"]["contrasts"]["35-34"]["long_nll"]["estimate"] *= -1
        with self.assertRaises(ValueError):
            window.render(data)

    def test_phase_swap_preserves_total(self):
        data = deepcopy(self.records)
        counts = data["attention-34-35.json"]["window"]["attention"]["phases"]
        counts["forward"]["calls"] += 1
        counts["backward_grad_enabled"]["calls"] -= 1
        with self.assertRaises(ValueError):
            window.render(data)

    def test_shift_and_gap(self):
        for field in ("max_previous_ids", "last_reachable_gap"):
            data = deepcopy(self.records)
            data["window-reach.json"][field] -= 1
            with self.assertRaises(ValueError):
                window.render(data)

    def test_probe_ceiling(self):
        data = deepcopy(self.records)
        data["window-reach.json"]["spans"]["524288"]["development_net_ceiling_per_language"] = 1
        with self.assertRaises(ValueError):
            window.render(data)
