"""Single-process CPU checks on complete generated updates and extreme target patterns."""

from collections import Counter
from unittest import TestCase

import torch

from architecture import build_model, corruption, extract_teacher, preset
from confirmation_training.binding import bind
from state_direct.tests import test_direct as direct_tests
from state_empty import bounds, distributed, probe
from state_loop import model, recipe
from state_speed.tests.test_speed import fixture
from stream_cast.replay import exact, gradients
import state_direct
import state_empty
import state_speed

_control = direct_tests.Paired.update
_trial = bind(_control, state_direct=state_empty)


class Parity(TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def test_training(self):
        for tiled in (False, True):
            data, teacher = fixture(1 if tiled else 2)
            for arm in ("D2",) if tiled else model.ARMS:
                with self.subTest(arm=arm, tiled=tiled):
                    cfg = recipe.Recipe(**recipe.design(arm))
                    base, trial = [direct_tests.student(arm, True, tiled) for _ in range(2)]
                    state_empty._install(trial)
                    exact(base.state_dict(), trial.state_dict(), "initial student")
                    control = _control(self, base, True, cfg, data, teacher)
                    actual = _trial(self, trial, True, cfg, data, teacher)
                    exact(
                        control, actual, "outputs, accumulated grads, clipping, weights and AdamW"
                    )
                    n = 64 if tiled else 20
                    skipped = 1 if tiled else 2
                    self.assertEqual(base.witness["backward"], n)
                    self.assertEqual(
                        trial.witness,
                        dict(backward=n - skipped, empty=skipped, empty_replay=skipped),
                    )

    def test_empty_and_single_token(self):
        data, _ = fixture(2)
        ids = data.ids[:1].clone()
        ids[0, [0, 63, 64, 287]] = 0
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(173)
            teacher = build_model(preset("tiny")).eval().requires_grad_(False)
            targets = extract_teacher(teacher, ids)
        for active in (None, 0, 63, 64, 287):
            with self.subTest(active=active):
                events = []
                mask, t, weight = corruption(ids, data.mask[:1], 42, decoder="ar")
                weight.zero_()
                if active is not None:
                    weight.flatten()[active] = 0.125
                for module in (state_direct, state_empty):
                    with torch.random.fork_rng(devices=[]):
                        torch.default_generator.manual_seed(42)
                        net = module.make("D2")
                    with state_speed.observe(net) as trace, module.row_scope(net) as counts:
                        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                            out = net(
                                ids,
                                mask,
                                t,
                                weight,
                                teacher=targets[:1],
                                seeds=[42],
                                group=2,
                                segment=64,
                            )
                            loss = out[0].sum() + 0.01 * out[-1].sum()
                        loss.backward()
                    self.assertEqual((counts.forward, counts.replay), (5, 5))
                    self.assertEqual(trace.forward, [0, 64, 128, 192, 256])
                    self.assertCountEqual(trace.backward, trace.forward)
                    self.assertFalse(trace.nested or trace.group_replay)
                    self.assertEqual(out[0].detach().item() > 0, active is not None)
                    events.append(([v.detach() for v in out], gradients(net)))
                exact(*events, "single target or empty row")
                self.assertEqual(net.witness["backward"], int(active is not None))
                self.assertEqual(net.witness["empty"], 5 - int(active is not None))

    def test_trace(self):
        trial = probe.compare()
        old, new = trial["state_direct"], trial["state_empty"]
        self.assertEqual(old["plain"], new["plain"])
        self.assertEqual(old["linked"]["nonempty_derivatives"], 3)
        self.assertEqual(new["linked"]["nonempty_derivatives"], 3)
        self.assertEqual(old["linked"]["empty_derivatives"], 2)
        self.assertEqual(new["linked"]["empty_derivatives"], 0)
        self.assertEqual(new["linked"]["fp32_result_bytes"], 19200)
        self.assertEqual(new["linked"]["bf16_result_bytes"], 9216)

    def test_mismatched_shapes_and_callers(self):
        net = state_empty.make("P2")
        for features, labels in ((0, 1), (1, 0)):
            with (
                self.assertRaisesRegex(ValueError, "matching streamed"),
                state_empty.row_scope(net),
            ):
                net._ce(torch.empty(features, 64), torch.zeros(labels, dtype=torch.long))
            self.assertFalse(net.witness)
            self.assertIsNone(net._lease)
        with (
            self.assertRaisesRegex(ValueError, "empty-tile"),
            state_empty.row_scope(state_direct.make("P1")),
        ):
            pass
        with self.assertRaisesRegex(ValueError, "direct CPU"), state_direct.row_scope(net):
            pass
        with self.assertRaisesRegex(ValueError, "generated tiny"):
            state_empty.make("P2", "200m")

    def test_adapter_and_bounds(self):
        # Inspect the generated driver bindings and rank arithmetic only.
        factory = distributed._build.__globals__["make"]
        self.assertIs(factory("P1", "both", "tiny")._ce.__func__, state_empty._ce)
        self.assertIs(distributed._run.__globals__["update"], distributed._update)
        for step, rank, skip, used in ((1, 0, 0, 8), (1, 1, 1, 7), (2, 0, 2, 8), (2, 1, 0, 10)):
            counts = Counter(empty=skip, empty_replay=skip, backward=used)
            distributed._check(counts, step, rank)
            counts["backward"] -= 1
            with self.assertRaises(ValueError):
                distributed._check(counts, step, rank)
        d = bounds.estimate(524288)
        self.assertEqual(d["skipped"], [448, 508])
        self.assertEqual(d["table_derivatives"], 25088)
        self.assertLess(d["max_fraction"], 0.021)
        with self.assertRaises(ValueError):
            bounds.estimate(65536)
