"""Single-process CPU probes with generated rows and a frozen, randomly initialized teacher."""

from copy import deepcopy
from unittest import TestCase

import torch

from architecture import build_model, corruption, extract_teacher, preset
from confirmation_training.binding import bind
from state_loop import model, recipe
from stream_c4 import audit
from stream_cast.replay import adam, exact, gradients
from stream_joint.audit import _registration, generated
from stream_outer.audit import _measure
from stream_state import MODES, make, row_scope
from training import objective


def machine(arm, mode):
    torch.default_generator.manual_seed(42)
    net = make(arm, mode).train()
    return net, audit.optimizer(net, False)


def batches():
    torch.default_generator.manual_seed(173)
    teacher = build_model(preset("tiny")).eval().requires_grad_(False)
    for step in (1, 2):
        data, _, batch = generated(step)
        if step == 2:
            # As in outer_clip, concentrate the labels to force active clipping.
            data.x.reshape(4, -1, 8)[:, :, 1:] = 44
        ids = torch.from_numpy(data.x.astype("int64"))
        fixed = extract_teacher(teacher, ids)
        assert not fixed.requires_grad and fixed.shape == (*ids.shape, teacher.cfg.d_model)
        yield data, batch, fixed


class Training(TestCase):
    def update(self, pair, cfg, step, fixture):
        net, opt = pair
        data, batch, fixed = fixture
        for group in opt.param_groups:
            group["lr"] = cfg.lr(step, step * 524288)
        opt.zero_grad(set_to_none=True)
        record = []
        segment = 32 if step == 1 else 64
        self.assertEqual(batch.width > 2 * segment, step == 2)
        for i in range(batch.size):
            row, flag, seeds = objective.inputs(data, 0, [i], step, torch.device("cpu"), cfg)
            self.assertEqual(row[-1].sum().item(), 11 if flag.item() else batch.width)
            target = fixed[i : i + 1]
            with row_scope(net) as count:
                lease = getattr(net, "_lease", None)
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(*row, segment=segment, group=2, seeds=seeds, teacher=target)
                    loss, stats = objective.combine(out, flag, batch, cfg, 1)
                loss.backward()
            self.assertIsNone(getattr(net, "_lease", None))
            self.assertGreater(out[-1].detach().item(), 0.0)
            if count is not None:
                self.assertIsNone(lease.payload)
                self.assertEqual((count.forward, count.casts, count.backward), (step + 1, 1, 1))
                self.assertGreaterEqual(count.replay, step + 1)
                self.assertEqual(count.bytes, 2 * net.cfg.text_vocab * net.cfg.embed_width)
            record.append((tuple(v.detach() for v in out), loss.detach(), stats))
        before = deepcopy(gradients(net))
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        if step == 2:
            self.assertGreater(norm.item(), 1.0)
            coefficient = 1.0 / (norm + 1e-6)
            exact(
                {k: g * coefficient if g is not None else None for k, g in before.items()},
                gradients(net),
                "active clipping",
            )
        old_table = net.table.weight.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(old_table, net.table.weight))
        return (
            record,
            before,
            norm,
            deepcopy(gradients(net)),
            deepcopy(net.state_dict()),
            deepcopy(adam(net, opt, step)),
        )

    def test_trajectory_and_resume(self):
        self.assertEqual(torch.get_num_threads(), 1)
        fixtures = list(batches())
        original = [f[-1].clone() for f in fixtures]
        for arm in model.ARMS:
            cfg = recipe.Recipe(**recipe.design(arm, 120))
            self.assertEqual(cfg.state_weight, 0.01)
            for mode in MODES:
                with self.subTest(arm=arm, mode=mode):
                    pair = machine(arm, mode)
                    net = pair[0]
                    self.assertEqual(net.cfg, model.preset(arm, "tiny"))
                    self.assertIsInstance(net.refiner, model.StateReader)
                    initial = (
                        _registration(pair),
                        deepcopy(net.state_dict()),
                        deepcopy(dict(net.named_buffers())),
                    )
                    if mode == "native":
                        ref = initial
                        expected = []
                    else:
                        exact(ref, initial, "registration and initialization")
                    for step, data in enumerate(fixtures, 1):
                        if step == 2 and mode != "native":
                            pair = bind(audit.restore, machine=machine)(*pair, arm, mode)
                            exact(_registration(pair), ref[0], "restart registration")
                            exact(adam(*pair, 1), expected[0][-1], "restart AdamW")
                            exact(dict(pair[0].named_buffers()), ref[-1], "restart target basis")
                        step_out = self.update(pair, cfg, step, data)
                        if mode == "native":
                            expected.append(step_out)
                        else:
                            exact(
                                expected[step - 1],
                                step_out,
                                "loss, auxiliary, gradients, weights, AdamW",
                            )
                        exact(data[-1], original[step - 1], "frozen target")


def generated_row(net, n):
    gen = torch.Generator().manual_seed(31)
    ids = torch.randint(0, 96, (1, n), generator=gen)
    target = torch.randn(1, n, net.cfg.d_model, generator=gen)
    return (ids, *corruption(ids, torch.zeros_like(ids), 42, decoder="ar")), target


class Controls(TestCase):
    def test_cast_and_recomputation(self):
        for arm, segment in (("P2", 288), ("D2", 96)):
            for mode in MODES:
                net, _ = machine(arm, mode)
                inputs, teacher = generated_row(net, 320)
                meter = audit.Audit(net)
                with row_scope(net) as lease, _measure(net, meter):
                    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                        stats = net(*inputs, teacher=teacher, seeds=[42], segment=segment, group=2)
                        loss = stats[0].sum() / 320 + 0.01 * stats[-1].sum()
                    meter.backward = True
                    loss.backward()
                forward, replay = (3, 3) if segment == 288 else (4, 6)
                if mode in ("cast", "both"):
                    self.assertEqual(meter.calls, [1, 0])
                    self.assertEqual(lease.forward, forward)
                    self.assertEqual(lease.replay, replay + (forward if mode == "cast" else 0))
                else:
                    self.assertEqual(
                        meter.calls, [forward, replay + (forward if mode == "native" else 0)]
                    )
                work = tuple(p["matrix"] for p in meter.ops)
                # Tiny-shape ATen mm and bmm counts. These version-sensitive
                # regression anchors reproduce the table in README.md.
                fwd, back, kept = {
                    "P2": (51317888, 190285056, 154731776),
                    "D2": (51318016, 221076096, 185522816),
                }[arm]
                self.assertEqual(work, (fwd, kept if mode in ("retain", "both") else back))
                if mode == "native":
                    ref = work
                    output = [v.detach() for v in stats], gradients(net)
                else:
                    exact(output, ([v.detach() for v in stats], gradients(net)), "traced output")
                    self.assertEqual(work[0], ref[0])
                    if mode in ("retain", "both"):
                        self.assertLess(work[1], ref[1])
                    else:
                        self.assertEqual(work[1], ref[1])

    def test_teacher_is_training_only(self):
        for arm in model.ARMS:
            net, _ = machine(arm, "both")
            inputs, teacher = generated_row(net, 96)
            teacher.requires_grad_()

            def train(target):
                net.zero_grad(set_to_none=True)
                with row_scope(net):
                    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                        stats = net(*inputs, teacher=target, seeds=[72], segment=32, group=2)
                        loss = stats[0].sum() / 96 + 0.01 * stats[-1].sum()
                    loss.backward()
                return [v.detach() for v in stats]

            first, other = train(teacher), train(-teacher)
            exact(first[:-1], other[:-1], "teacher changed prediction")
            self.assertFalse(torch.equal(first[-1], other[-1]))
            self.assertIsNone(teacher.grad)
            net.eval()
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                prediction = net(*inputs, segment=32, group=2, seeds=[72], ck=False)
            exact(first[:-1], list(prediction[:-1]), "prediction without teacher")
            self.assertEqual(prediction[-1].item(), 0.0)

    def test_release_and_bounds(self):
        net, _ = machine("D2", "both")
        inputs, teacher = generated_row(net, 96)
        with self.assertRaisesRegex(ValueError, "frozen teacher"), row_scope(net):
            net(*inputs)
        self.assertIsNone(net._lease)
        with self.assertRaisesRegex(ValueError, "one streamed"), row_scope(net):
            net(*inputs, teacher=teacher, policy=(1, 32, 0))
        with self.assertRaisesRegex(ValueError, "missing streamed"), row_scope(net):
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                net(*inputs, teacher=teacher, segment=32, group=2)
            lease = net._lease
        self.assertIsNone(net._lease)
        self.assertIsNone(lease.payload)
        with self.assertRaisesRegex(ValueError, "master changed"), row_scope(net):
            with torch.no_grad():
                net.table.weight.add_(1.0)
        self.assertIsNone(net._lease)
        large, target = generated_row(net, 4128)
        with self.assertRaisesRegex(ValueError, "retention study"), row_scope(net):
            net(*large, teacher=target, segment=4128)
        self.assertIsNone(net._lease)
