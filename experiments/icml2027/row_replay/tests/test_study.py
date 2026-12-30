"""Placement, normalization, work and row isolation for the generated CPU rehearsal."""

from collections import Counter
from types import SimpleNamespace
import unittest

import torch

from row_replay import study, worker
from training import objective


class SettingsTest(unittest.TestCase):
    def test_fixed_grid(self):
        self.assertEqual(len(set(worker.GRID)), 8)
        self.assertEqual(worker.GRID[0], ("diffusion", "fp32", 4))
        self.assertEqual(worker.GRID[-1], ("ar", "bf16", 2))
        for decoder in ("diffusion", "ar"):
            c, recipe, view = study.setup(decoder)
            self.assertEqual(c.hierarchy, decoder == "diffusion")
            self.assertEqual(
                (c.retrieval, c.refinement, c.rounds, c.steps, c.copy_dim, c.ce_chunk),
                ("lexical", "deterministic", 2, 4, 0, 13),
            )
            self.assertEqual(
                objective.Batch.from_rows(view.rows, 256).coefficients(recipe),
                (0.95 / (12 * 256), 0.05 / 32, 0.0, 0.0),
            )

    def test_slots_and_seeds(self):
        for decoder in ("diffusion", "ar"):
            _, recipe, view = study.setup(decoder)
            counts = Counter()
            fingerprints = []
            for paired in (False, True):
                seen = {}
                for rank in range(8):
                    calls = study.groups(view.rows, rank, paired)
                    self.assertEqual(calls, [[rank, rank + 8]] if paired else [[rank], [rank + 8]])
                    for slots in calls:
                        rows, linked, seeds = objective.inputs(
                            view, 0, slots, 1, torch.device("cpu"), recipe
                        )
                        self.assertEqual(seeds, [109 + i for i in slots])
                        study._record_inputs(seen, slots, rows, linked, seeds)
                        if paired:
                            counts[int(linked.sum())] += 1
                self.assertEqual(sorted(seen), list(range(16)))
                fingerprints.append(seen)
            self.assertEqual(counts, {0: 5, 1: 2, 2: 1})
            self.assertEqual(*fingerprints)
            with self.assertRaisesRegex(ValueError, "slot seed"):
                study._record_inputs(seen, slots, rows, linked, seeds)

    def test_reject_unregistered_cases(self):
        for cell in (
            ("both", "ar", True, 2),
            ("paired_reduced", "ar", 1, 2),
            ("serial_nested", "diffusion", False, 8),
        ):
            with self.assertRaisesRegex(ValueError, "unregistered cell"):
                study.run(*cell)
        with self.assertRaisesRegex(ValueError, "placement"):
            study.groups([], 8, True)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            study.setup("other")

    def test_fixed_world_normalization(self):
        _, recipe, view = study.setup("ar")
        batch = objective.Batch.from_rows(view.rows, 256)
        for paired in (True, False):
            grads = []
            for rank in range(8):
                scores = torch.ones(16, requires_grad=True)
                for indices in study.groups(view.rows, rank, paired):
                    chosen = scores[indices]
                    linked = torch.tensor([bool(view.rows[i]["answers"]) for i in indices])
                    loss, _ = objective.combine(
                        (chosen, chosen * 0, chosen.mean() * 0), linked, batch, recipe, 8
                    )
                    loss.backward()
                grads.append({"row": scores.grad})
            reduced = study._reduce(grads)
            expected = torch.tensor(
                [0.05 / 32 if r["answers"] else 0.95 / (12 * 256) for r in view.rows]
            )
            self.assertTrue(torch.equal(reduced["row"], expected))
            grads[4]["row"] = None
            with self.assertRaisesRegex(ValueError, "missing trainable gradient"):
                study._reduce(grads)
            with self.assertRaisesRegex(ValueError, "missing trainable gradient"):
                study._reduce([{"row": None} for _ in range(8)])
            with self.assertRaisesRegex(ValueError, "world"):
                study._reduce(grads[:7])

    def test_meter(self):
        a, b = torch.ones(3, 2), torch.ones(2, 5)
        with study.Work() as meter:
            torch.mm(a, b)
            torch.addmm(torch.ones(5), a, b)
            torch.bmm(a.expand(4, -1, -1), b.expand(4, -1, -1))
            torch.sum(a)
        self.assertEqual(meter.counts, dict(matmuls=3, matrix_flops=2 * 3 * 2 * 5 * 6))

    def test_reject_input_change(self):
        ref = SimpleNamespace(inputs=list(range(16)), initial="a")
        for trial in (
            SimpleNamespace(inputs=ref.inputs, initial="b"),
            SimpleNamespace(inputs=list(reversed(ref.inputs)), initial="a"),
        ):
            with self.assertRaisesRegex(ValueError, "effective inputs"):
                worker.compare(ref, trial)


class IsolationTest(unittest.TestCase):
    def test_row_perturbation(self):
        """Changing the linked partner cannot change a plain row or its lexical routes."""
        for decoder in ("diffusion", "ar"):
            cfg, recipe, view = study.setup(decoder)
            rank = next(
                i for i in range(8) if not view.rows[i]["answers"] and view.rows[i + 8]["answers"]
            )
            slots = [rank, rank + 8]
            rows, linked, seeds = objective.inputs(view, 0, slots, 1, torch.device("cpu"), recipe)
            self.assertEqual(linked.tolist(), [False, True])
            x, *rest = rows
            alt = x.clone()
            alt[1] = (x[1] + 1) % cfg.text_vocab
            for reduced in (False, True):
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(study.SEED)
                    model = study.Student(cfg, reduced).train()
                model.counters = {"forward": Counter()}
                model.forward_pass = True

                def score(ids):
                    model.chosen.clear()
                    out = model(ids, *rest, segment=64, group=2, ck=True, policy=None, seeds=seeds)
                    return out[0].detach(), torch.cat(model.chosen, dim=1)

                before, pages_before = score(x)
                after, pages_after = score(alt)
                self.assertTrue(torch.equal(pages_before[0], pages_after[0]))
                self.assertTrue(torch.equal(before[0], after[0]))
                self.assertNotEqual(before[1].item(), after[1].item())

    def test_native_segment_and_gradients(self):
        """Use a fresh native module and no counters as an independent reference."""
        for decoder, bf16, group in (("diffusion", True, 2), ("ar", False, 4)):
            cfg, recipe, view = study.setup(decoder)
            rows, linked, seeds = objective.inputs(view, 0, [0, 8], 1, torch.device("cpu"), recipe)
            batch = objective.Batch.from_rows(view.rows, 256)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(study.SEED)
                native = study.Model(cfg).train()
                measured = study.Student(cfg, False).train()
                measured.load_state_dict(native.state_dict())
            with self.assertRaisesRegex(ValueError, "missing trainable gradient"):
                study._grads(measured)
            measured.counters = {"forward": Counter(), "backward": Counter()}
            observed = []
            for model in (native, measured):
                measured.forward_pass = True
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                    pred = model(*rows, segment=64, group=group, ck=True, policy=None, seeds=seeds)
                    loss, _ = objective.combine(pred, linked, batch, recipe, 8)
                measured.forward_pass = False
                loss.backward()
                observed.append(
                    (
                        study.fingerprint({str(i): v.detach() for i, v in enumerate(pred)}),
                        study.fingerprint(study._grads(model)),
                    )
                )
            self.assertEqual(*observed)
            self.assertEqual(
                measured.projection_dtypes, {torch.bfloat16 if bf16 else torch.float32}
            )
