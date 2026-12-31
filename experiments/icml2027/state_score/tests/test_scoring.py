import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluation import development as dev
from evaluation.long_context import digest
from state_intervention import MODES, score_suffix
from state_loop import layout
from state_loop.model import ARMS, make
from state_score import _documents, matched_seeds, paired
from state_score.stats import summarize


def fixture(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(435)
        model = make(arm, "tiny").eval()
        tokens = torch.randint(96, (2, 160))
        tokens[:, 80:96] = tokens[:, 16:32]
        return model, tokens


class Scoring(unittest.TestCase):
    def test_native_parity_and_intervention_null(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                m, seq = fixture(arm)
                result = paired(m, seq, [27, 58], short=96, suffix=64, feedback=True)
                self.assertEqual(result.shape, (2, 2, 3, 2, 3, 64))
                if arm[0] == "P":
                    self.assertTrue(torch.equal(result[:, :, 0], result[:, :, 2]))
                if arm[1] == "1":
                    self.assertTrue(torch.equal(result[..., 0, :], result[..., 2, :]))
                for w, width in enumerate((96, 160)):
                    crop = seq[:, -width:]
                    stock = dev.score_suffix(m, crop, 64, head_off=True)
                    for head, key in enumerate(("nll", "head_off_nll")):
                        x = result[:, w, 0, head, 0].mean(-1)
                        self.assertEqual(x.tolist(), [item[key] for item in stock])
                        if arm == "D2":
                            scores = score_suffix(m, crop, suffix=64, copy=head == 0)
                            for i, mode in enumerate(MODES):
                                self.assertTrue(torch.equal(result[:, w, 0, head, i], scores[mode]))

    def test_full_paired_geometry(self):
        model, _ = fixture("D2")
        seq = torch.randint(96, (1, 16384), generator=torch.Generator().manual_seed(53))
        scores = paired(model, seq, [78])
        for i, width in enumerate((4096, 16384)):
            native = dev.score_suffix(model, seq[:, -width:], head_off=True)[0]
            self.assertEqual(scores[0, i, 0, 0, 0].mean().item(), native["nll"])
            self.assertEqual(scores[0, i, 0, 1, 0].mean().item(), native["head_off_nll"])

    def test_only_the_latent_counter_changes(self):
        m, seq = fixture("D1")
        draws, offsets = [], []
        m.refiner.register_forward_pre_hook(lambda _, args: offsets.append(args[5]))
        m.refiner.cells[0].register_forward_pre_hook(lambda _, args: draws.append(args[:2]))
        paired(m, seq, [0, 231], short=96, suffix=64)
        self.assertEqual(offsets, [1, 1, 1, 3, 3])
        self.assertFalse(torch.equal(draws[0][0], draws[3][0]))
        self.assertTrue(torch.equal(draws[1][0], draws[3][0]))
        self.assertTrue(torch.equal(draws[2][0], draws[4][0]))
        self.assertFalse(torch.equal(draws[2][0][0], draws[2][0][1]))
        self.assertTrue(torch.equal(draws[0][1], draws[2][1]))
        self.assertTrue(torch.equal(draws[3][1], draws[4][1]))
        # Actual 200M student geometry. Check counters before the Gaussian transform.
        seeds = list(range(42, 275))
        short = matched_seeds(seeds, 16384 - 4096, 160)
        for a, b in zip(seeds, short, strict=True):
            self.assertEqual(
                (a * 0x1E35A7BD + 16128 * 160) % 2**32, (b * 0x1E35A7BD + 3840 * 160) % 2**32
            )

    def test_future_tokens_and_invalid_ordinals(self):
        m, seq = fixture("D2")

        def run(rows):
            return paired(m, seq, rows, short=96, suffix=64, feedback=True)

        before = run([4, 5])
        seq[:, -16:] = (seq[:, -16:] + 1) % 96
        after = run([4, 5])
        self.assertTrue(torch.equal(before[..., :-16], after[..., :-16]))
        for rows in ([4, 4], [0, 232], [True, 7], [55]):
            with self.assertRaises(ValueError):
                run(rows)

    def test_exact_panel_binding(self):
        docs = np.zeros((4, 64, 16384), dtype="<u4")
        docs[:, :, -1] = np.arange(1, 257).reshape(4, 64)
        suffixes = [
            [name, i, dev._digest(row), dev._digest(row[-256:]), 256]
            for d, name in enumerate(dev.DOMAINS)
            for i, row in enumerate(docs[d, :58])
        ]
        pin = digest(
            dict(
                panel=layout.PANEL,
                tokenizer=dev.TOKENIZER,
                retrieve=False,
                suffixes=suffixes,
                probes=[],
            )
        )
        with (
            patch.object(layout, "_documents", return_value=docs),
            patch.object(layout, "_lengths", return_value=np.ones(257, dtype=int)),
            patch.object(layout, "SUFFIXES", pin),
        ):
            windows = _documents(None)
            np.testing.assert_array_equal(windows, docs[:, :58].reshape(232, 16384))
            docs[2, 22, 0] = 5
            with self.assertRaisesRegex(ValueError, "development binding"):
                _documents(None)

    def test_direct_draws_and_contrast_signs(self):
        rng = np.random.default_rng(723)
        loss = rng.uniform(1.0, 4.0, (232, 2, 3, 2, 3, 256)).astype(np.float32)
        loss[:, 1, 1] = loss[:, 1, 0]
        result = summarize(loss)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["targets"], 59392)
        table = result["nats_per_token"]
        short, full = loss[:, 0, 2, 0, 0].astype(float), loss[:, 1, 2, 0, 0].astype(float)
        context = (short - full).mean(-1).reshape(4, 58)
        rng = np.random.default_rng(42)
        sampled = sum(row[rng.integers(58, size=(10000, 58))].mean(1) for row in context) / 4
        item = table["document.live.context"]
        self.assertAlmostEqual(item["mean"], context.mean())
        self.assertAlmostEqual(item["first"], (short - full)[:, ::32].mean())
        self.assertAlmostEqual(item["mean"], (item["first"] + 31 * item["later"]) / 32)
        np.testing.assert_allclose(item["ci95"], np.quantile(sampled, [0.025, 0.975]), atol=1e-14)
        self.assertAlmostEqual(
            table["document.live.sensitivity"]["mean"],
            context.mean() - table["native.live.context"]["mean"],
        )
        self.assertAlmostEqual(
            table["document.pointer.16k"]["mean"],
            loss[:, 1, 2, 1, 0].mean(dtype=float) - full.mean(),
        )
        self.assertAlmostEqual(
            table["document.live.16k.feedback"]["mean"],
            loss[:, 1, 2, 0, 2].mean(dtype=float) - full.mean(),
        )
        self.assertAlmostEqual(
            table["document.live.16k.total"]["mean"],
            table["document.live.16k.feedback"]["mean"] + table["document.live.16k.skip"]["mean"],
        )
        with self.assertRaises(ValueError):
            summarize(loss[:-1])
        loss[0, 1, 1, 0, 0, 0] += 1
        with self.assertRaises(ValueError):
            summarize(loss)
