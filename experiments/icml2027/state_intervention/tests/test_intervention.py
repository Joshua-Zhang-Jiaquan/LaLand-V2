from contextlib import ExitStack
import math
import unittest

import torch
from torch.nn import functional as F

from architecture.refinement import gaussian
from evaluation import development
from iterative.reader import feedback_enabled
from state_intervention import MODES, decompose, prepare, score_suffix
from state_loop.model import ARMS, make


def fixture(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = make(arm, "tiny").eval()
        seq = torch.randint(96, (1, 160))
        # Repeated pages make retrieved IDs and alignment informative.
        seq[:, 80:96] = seq[:, 16:32]
        seq[:, 96:104] = seq[:, 32:40]
        return model, seq


def logits(model, blocks, rot, prepared, copy=True):
    plan, bank = prepared[:2]
    h = model.denoise(blocks, None, rot, plan, bank)[0]
    return model.score_slots(h, bank, torch.ones_like(blocks, dtype=torch.bool), copy=copy)


def traced(model, x, rot, past, mode):
    reader = model.refiner
    calls, queries, outputs = [], [], []
    with ExitStack() as cleanup:

        def watch(module, store):
            handle = module.register_forward_hook(
                lambda _, args, result: store.append((args, result))
            )
            cleanup.callback(handle.remove)

        watch(reader.cells[0], calls)
        watch(reader.query, queries)
        watch(reader.norm, outputs)
        result = prepare(model, x, rot, mode=mode, past=past, seeds=723)
    assert len(queries) == len(outputs) == 1
    return result, calls, queries[0][1], outputs[0][0][0]


def advance(arm, z, v):
    steps = int(arm[1])
    delta = math.pi / (2 * steps)
    if arm[0] == "D":
        return math.cos(delta) * z - math.sin(delta) * v.float()
    return z + v.float() / steps


class Intervention(unittest.TestCase):
    def equal(self, a, b):
        self.assertEqual(a.dtype, b.dtype)
        self.assertTrue(
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        )

    @torch.no_grad()
    def test_transition_and_native_parity(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                m, seq = fixture(arm)
                past = m.commit(seq[:, :96])
                x = seq[:, 96:].reshape(1, 2, 32)
                rot = m.rotation(x, 96)
                steps = int(arm[1])
                runs = {mode: traced(m, x, rot, past, mode) for mode in MODES}
                ref, live, query, _ = runs["native"]
                z0, cond, angle = live[0][0]
                self.equal(z0, gaussian(cond, 723, 3) if arm[0] == "D" else torch.zeros_like(cond))
                self.assertEqual(angle, math.pi / 2)
                z1 = advance(arm, z0, live[0][1])
                for mode, (out, calls, q, final) in runs.items():
                    self.assertEqual(len(calls), steps)
                    self.equal(q, query)
                    self.equal(out[2], ref[2])
                    self.equal(out[1][5].bias, ref[1][5].bias)
                    self.equal(calls[0][1], live[0][1])
                    for i, ((state, c, theta), _) in enumerate(calls):
                        self.equal(c, cond)
                        self.assertEqual(theta, (steps - i) * math.pi / (2 * steps))
                        self.equal(state, z1 if i and mode == "native" else z0)
                    source = z1 if steps == 2 and mode != "reset" else z0
                    self.equal(final, advance(arm, source, calls[-1][1]))
                    if mode != "skip_only":
                        original = m.prepare(
                            x,
                            rot,
                            training_labels=False,
                            past=past,
                            seeds=723,
                            diagnostics={"no_feedback": True} if mode == "reset" else None,
                        )
                        self.equal(out[0], original[0])
                        self.equal(logits(m, x, rot, out), logits(m, x, rot, original))
                if steps == 2:
                    self.equal(runs["reset"][1][1][1], runs["skip_only"][1][1][1])
                outputs = {k: logits(m, x, rot, v[0]) for k, v in runs.items()}
                for a, b in (("native", "reset"), ("native", "skip_only"), ("skip_only", "reset")):
                    self.assertEqual(torch.equal(outputs[a], outputs[b]), steps == 1)

    @torch.no_grad()
    def test_actual_paired_likelihoods(self):
        for arm in ARMS:
            m, seq = fixture(arm)
            stock = development.score_suffix(m, seq, suffix=64, head_off=True)[0]
            for copy in (True, False):
                with self.subTest(arm=arm, copy=copy):
                    scores = score_suffix(m, seq, suffix=64, copy=copy)
                    self.assertEqual(scores["native"].shape, (1, 64))
                    self.assertEqual(
                        scores["native"].mean().item(), stock["nll" if copy else "head_off_nll"]
                    )
                    past = m.commit(seq[:, :96])
                    x = seq[:, 96:].reshape(1, 2, 32)
                    rot = m.rotation(x, 96)
                    for mode in MODES:
                        out = prepare(m, x, rot, past=past, mode=mode)
                        ce = F.cross_entropy(
                            logits(m, x, rot, out, copy), x.flatten(), reduction="none"
                        )
                        self.equal(ce, scores[mode].flatten())
                    e = decompose(scores)
                    self.equal(e["total"], e["feedback"] + e["skip"])
                    if arm[1] == "1":
                        self.assertFalse(any(d.count_nonzero() for d in e.values()))

    @torch.no_grad()
    def test_resolvable_cell_effects_at_both_heads(self):
        # Short synthetic suffixes can give identical FP32 target scores after
        # a change in logits. Use all eight blocks for this sensitivity check.
        for arm in ("P2", "D2"):
            m, seq = fixture(arm)
            for copy in (True, False):
                scores = score_suffix(m, seq.repeat(1, 2), suffix=256, copy=copy)
                for key, delta in decompose(scores).items():
                    with self.subTest(arm=arm, copy=copy, effect=key):
                        self.assertTrue(delta.count_nonzero())

    @torch.inference_mode()
    def test_bf16_replay_with_independent_row_seeds(self):
        m, seq = fixture("D2")
        batch = seq.expand(2, -1)
        seeds = torch.tensor([8, 57])
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            a = score_suffix(m, batch, suffix=32, seeds=seeds)
            b = score_suffix(m, batch, suffix=32, seeds=seeds)
            for key in MODES:
                self.equal(a[key], b[key])
                self.assertFalse(torch.equal(a[key][0], a[key][1]))

    @torch.no_grad()
    def test_strict_prefix_for_each_mode(self):
        for arm in ARMS:
            m, seq = fixture(arm)
            past = m.commit(seq[:, :96])
            x = seq[:, 96:].reshape(1, 2, 32)
            rot = m.rotation(x, 96)
            changed = x.clone()
            changed.flatten()[11:] = (changed.flatten()[11:] + 1) % 96
            for mode in MODES:
                with self.subTest(arm=arm, mode=mode):

                    def run(tokens):
                        out = prepare(m, tokens, rot, past=past, mode=mode, seeds=67)
                        return logits(m, tokens, rot, out)

                    a, b = run(x), run(changed)
                    self.equal(a[:12], b[:12])
                    self.assertFalse(torch.equal(a[12:], b[12:]))
                    # The same prefix on the read-only, next-token path.
                    block = torch.full_like(x[:, :1], m.cfg.mask_id)
                    block[:, :, :11] = x[:, :1, :11]
                    r = m.rotation(block, 96)
                    out = prepare(m, block, r, past=past, mode=mode, seeds=67, read_only=True)
                    online = logits(m, block, r, out)[11]
                    torch.testing.assert_close(online, a[11], atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_restoration_on_failure_and_success(self):
        m, seq = fixture("D2")
        x = seq.reshape(1, -1, 32)
        rot = m.rotation(x)
        reader = m.refiner
        cell = reader.cells[0]
        params = {name: (p, p.clone()) for name, p in m.named_parameters()}

        def normal():
            return logits(m, x, rot, m.prepare(x, rot, training_labels=False))

        expected = normal()
        for mode in MODES:
            token = feedback_enabled.set(False)
            try:

                def fail(_, args):
                    if args[2] < math.pi / 2:
                        raise RuntimeError("deliberate failure")

                hook = cell.register_forward_pre_hook(fail)
                try:
                    with self.assertRaisesRegex(RuntimeError, "deliberate"):
                        prepare(m, x, rot, mode=mode)
                finally:
                    hook.remove()
                self.assertFalse(feedback_enabled.get())
                prepare(m, x, rot, mode=mode)
                self.assertFalse(feedback_enabled.get())
                self.assertIs(m.refiner, reader)
                self.assertIs(reader.cells[0], cell)
                self.equal(expected, normal())
            finally:
                feedback_enabled.reset(token)
        for name, p in m.named_parameters():
            self.assertIs(p, params[name][0])
            self.equal(p, params[name][1])

    def test_reject_unsupported_inputs_and_check_signs(self):
        m, seq = fixture("P2")
        with self.assertRaises(ValueError):
            score_suffix(m, seq, suffix=31)
        with self.assertRaises(ValueError):
            prepare(m, None, None, mode="shuffled")
        with self.assertRaises(ValueError):
            score_suffix(m.train(), seq, suffix=32)
        z = dict(
            native=torch.tensor([1.0]), reset=torch.tensor([4.0]), skip_only=torch.tensor([3.0])
        )
        self.assertEqual(decompose(z), dict(feedback=2.0, skip=1.0, total=3.0))
        with self.assertRaises(ValueError):
            decompose(dict(z, native=torch.zeros(2)))
