"""Tiny generated CPU comparisons against the unchanged F2 controls."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from aged_linear import observation as aged
from count_cross import observation as cross
from cycle_four.model import make
from donor_65.score import read
from source_131.observation import history, measure as reference
from window_gain import digest


class Cross(TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            cls.net = make("F2", "tiny").eval()
            cls.ids = torch.randint(0, 38, (2, 12288))
            cls.ids[0, 2000:2016] = cls.ids[0, -272:-256]
        with torch.inference_mode(), torch.autocast(
            "cpu", dtype=torch.bfloat16, cache_enabled=False
        ):
            old, flags, cls.routes = reference(cls.net, cls.ids, tail=4096)
            cls.changed = flags[:, [2, 5]].any()
            cls.prior = old.reshape(2, 18, 8, 32)
            cls.ordered = digest(cls.routes)

    def run_case(self, fn=cross.measure, **kwargs):
        args = dict(net=self.net, ids=self.ids, prior=self.prior, ordered=self.ordered, tail=4096)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            return fn(**{**args, **kwargs})

    def test_repeated_controls_and_new_cell(self):
        self.assertTrue(self.changed)
        original, _ = self.run_case(aged.measure)
        with patch.object(self.net, "commit", wraps=self.net.commit) as commit:
            scores, audits = self.run_case(audit=True)
        # Two shared old chunks and four views each with one guard and two suffixes.
        sizes = [call.args[0].size(1) for call in commit.call_args_list]
        self.assertEqual(sizes.count(3840), 8)
        self.assertEqual(sizes.count(4096), 6)
        self.assertEqual(len(sizes), 14)
        self.assertEqual(scores.shape, (2, 2, 4, 2, 8, 32))
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(len(audits), 4)
        for row in audits:
            self.assertTrue(row["verified_primary"] and row["verified_pages"])
            self.assertNotIn("reset_invariant", row)
            self.assertEqual(row["mutations_checked"], 1)
            self.assertEqual((row["background_min"], row["background_max"]), (7888, 12208))
            self.assertTrue(0 < row["mass_min"] <= row["mass_max"])
            self.assertLessEqual(row["split_max_scaled"], 64 * np.finfo(np.float32).eps)
        keep = [0, 1, 3]
        self.assertEqual(scores[:, :, keep].tobytes(), original[:, :, keep].tobytes())
        self.assertTrue((scores[:, :, 0] != scores[:, :, 2]).any())
        self.assertTrue((scores[:, :, 1] != scores[:, :, 2]).any())
        # A single uninterrupted prefill, then change only the decoder count.
        denoise = self.net.denoise

        def change(labels, t, rot, plan, bank):
            counts = torch.arange(12032, 12288, 32)[None] - 48 - 4096
            return denoise(labels, t, rot, plan, (*bank[:4], counts, bank[5]))

        with torch.inference_mode(), torch.autocast(
            "cpu", dtype=torch.bfloat16, cache_enabled=False
        ), patch.object(self.net, "denoise", change):
            for dest in (0, 1):
                for swap in (0, 1):
                    view = history(self.ids, dest ^ swap, dest, 4096)
                    prefix = self.net.commit(view[:, :-256])
                    local = torch.tensor(self.routes[dest][0])[None]
                    _, raw, _ = read(self.net, view, prefix, local)
                    self.assertEqual(raw.numpy().tobytes(), scores[dest, swap, 2].tobytes())
        fast, empty = self.run_case()
        self.assertEqual(empty, [])
        self.assertEqual(fast.tobytes(), scores.tobytes())

    def test_inputs_routes_and_original_scores(self):
        bad = self.prior.copy()
        bad[0, 8, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "native likelihood"):
            self.run_case(prior=bad)
        with self.assertRaisesRegex(ValueError, "translated"):
            self.run_case(ordered="0" * 64)
        for kw in (dict(audit=1), dict(ids=self.ids[:, :-32]), dict(prior=self.prior[:, :17])):
            with self.assertRaisesRegex(ValueError, "reciprocal"):
                self.run_case(**kw)

    def test_explicit_prior_both_states(self):
        scale = aged._scale
        for corrupt in (1.0, 0.5):
            def altered(initial, boundary, factor):
                state = scale(initial, boundary, factor)
                if factor == corrupt:
                    prior = state.prior.clone()
                    prior[..., 0] += 1
                    return state._replace(prior=prior)
                return state

            with self.subTest(factor=corrupt), patch.object(aged, "_scale", altered):
                with self.assertRaisesRegex(ValueError, "explicit split"):
                    self.run_case(audit=True)

    def test_mutation_targets_full_state_reduced_count(self):
        denoise = self.net.denoise

        def leak(labels, t, rot, plan, bank):
            hidden, anchor, mass = denoise(labels, t, rot, plan, bank)
            if labels[0, -1, 11] != self.ids[0, -21]:
                self.assertEqual(int(bank[4][0, 0]), 7888)
                # The count used for decoding is smaller than the actual state mass.
                aged._mass(bank[0], bank[4] + 4096)
                hidden[0, -1, 11, 0] += 1
            return hidden, anchor, mass

        with patch.object(self.net, "denoise", leak), self.assertRaisesRegex(
            ValueError, "unseen labels"
        ):
            self.run_case(audit=True)
