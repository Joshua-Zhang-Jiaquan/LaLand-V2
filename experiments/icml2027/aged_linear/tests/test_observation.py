"""Generated reciprocal F2 histories only, including a deliberately distant match."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from aged_linear import observation as aged
from cycle_four.model import make
from donor_65.score import read
from source_131.observation import measure as reference
from window_gain import digest


class Adjust:
    """Independent scoring with the old forced reader and a changed count."""

    def __init__(self, net, debt):
        self.net = net
        self.debt = debt

    def __getattr__(self, name):
        return getattr(self.net, name)

    def prepare(self, *args, **kwargs):
        plan, bank, *rest = self.net.prepare(*args, **kwargs)
        return plan, (*bank[:4], bank[4] - self.debt, bank[5]), *rest


class Observations(TestCase):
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

    def run_case(self, **kw):
        args = dict(net=self.net, ids=self.ids, prior=self.prior, ordered=self.ordered, tail=4096)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            return aged.measure(**{**args, **kw})

    def test_paired(self):
        self.assertTrue(self.changed)
        scores, audits = self.run_case(audit=True)
        self.assertEqual(scores.shape, (2, 2, 4, 2, 8, 32))
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(len(audits), 4)
        for row in audits:
            self.assertTrue(
                row["verified_primary"] and row["verified_pages"] and row["reset_invariant"]
            )
            self.assertEqual(row["mutations_checked"], 1)
            self.assertEqual((row["background_min"], row["background_max"]), (3792, 12208))
            self.assertTrue(0 < row["mass_min"] <= row["mass_max"])
            self.assertLess(row["split_max_scaled"], 64 * np.finfo(np.float32).eps)
        np.testing.assert_array_equal(scores[:, 0, 0], self.prior[:, 8:10])
        np.testing.assert_array_equal(scores[:, 1, 0], self.prior[:, 15:17])
        np.testing.assert_array_equal(scores[:, 0, 2], scores[:, 1, 2])
        self.assertTrue((scores[:, :, 1] != scores[:, :, 3]).any())
        self.assertTrue((scores[:, 0, 1] != scores[:, 1, 1]).any())
        # Independent one-piece old context, native projection and scoring.
        with torch.inference_mode(), torch.autocast(
            "cpu", dtype=torch.bfloat16, cache_enabled=False
        ):
            view = self.ids[:1]
            initial = self.net.commit(view[:, :8192])
            local = torch.tensor(self.routes[0][0])[None]
            for p, (factor, debt) in enumerate(((1.0, 0), (0.5, 4096), (0.0, 8192), (0.5, 0))):
                scaled = initial._replace(full=initial.full * factor, prior=initial.prior * factor)
                prefix = self.net.commit(view[:, 8192:-256], state=scaled)
                _, raw, _ = read(Adjust(self.net, debt), view, prefix, local)
                np.testing.assert_array_equal(raw.reshape(2, 8, 32).numpy(), scores[0, 0, p])
        ordinary, empty = self.run_case()
        self.assertEqual(empty, [])
        np.testing.assert_array_equal(ordinary, scores)

    def test_wrong_bindings(self):
        bad = self.prior.copy()
        bad[0, 8, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "native likelihood"):
            self.run_case(prior=bad)
        with self.assertRaisesRegex(ValueError, "translated"):
            self.run_case(ordered="0" * 64)
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            self.run_case(ids=self.ids[:, :-32])

    def test_split_not_only_final_state(self):
        scale = aged._scale

        def altered(prefix, boundary, factor):
            state = scale(prefix, boundary, factor)
            if factor == 0.5:
                state.prior[..., 0] += 1
            return state

        with patch.object(aged, "_scale", altered), self.assertRaisesRegex(
            ValueError, "chronological"
        ):
            self.run_case(audit=True)

    def test_detects_future_label_leak(self):
        denoise = self.net.denoise

        def leak(labels, *args):
            hidden, anchor, mass = denoise(labels, *args)
            if labels[0, -1, 11] != self.ids[0, -21]:
                hidden[0, -1, 11, 0] += 1
            return hidden, anchor, mass

        with patch.object(self.net, "denoise", leak), self.assertRaisesRegex(
            ValueError, "unseen labels"
        ):
            self.run_case(audit=True)
