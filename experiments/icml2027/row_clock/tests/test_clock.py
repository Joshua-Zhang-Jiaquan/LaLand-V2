"""Generated serial BF16 updates on the single-thread CPU mirror only."""

from contextlib import contextmanager
import math
from unittest import TestCase

import torch

from architecture import refinement
from confirmation_training.binding import bind
import row_clock
import state_device
from state_joint import audit
from state_loop import model
from stream_cast.replay import exact

CPU = torch.device("cpu")


def request(arm, width):
    return state_device.Candidate(
        arm=arm, size="tiny", width=width, device=CPU, mode="cpu_mirror"
    )


def measured(req, enabled, seen):
    """Observe port traffic on the clock projection, including replay."""
    @contextmanager
    def enter(net):
        inputs = []
        clock = net.refiner.cells[0].clock

        def observe(_, args):
            inputs.append(args[0])  # Keep references so new allocations cannot reuse addresses.

        with clock.register_forward_pre_hook(observe), state_device.row_scope(net) as c:
            if enabled is None:
                yield c
                counts = None
            else:
                with row_clock.reuse(net, enabled=enabled) as counts:
                    yield c
        seen.append((counts, inputs))

    return bind(audit._step, _row=bind(audit._row, inputs=req.inputs, row_scope=enter))


class Meter(audit.CounterMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.erfinv.default:
            self.current["erfinv"] += 1
        return super().__torch_dispatch__(func, types, args, kwargs)


class Replay(TestCase):
    def test_matched_fresh_cached_and_original(self):
        self.assertEqual(torch.get_num_threads(), 1)
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                cfg = audit.settings(arm)
                rounds = int(arm[-1])
                noisy = int(arm.startswith("D"))
                delta = math.pi / (2 * rounds)
                angles = [(rounds - i) * delta for i in range(rounds)]
                expected = torch.tensor([[math.sin(a), math.cos(a)] for a in angles])
                modes = (None, False, True)
                for step in (1, 2):
                    data, target = audit.fixture(step)
                    width = target.size(1)
                    req = request(arm, width)
                    cuts = len(range(0, width, req.segment))
                    create = bind(audit.machine, make=lambda _: req.make())
                    if step == 1:
                        pairs = [create(arm, True) for _ in modes]
                    else:
                        restore = bind(audit.reference.restore, machine=create)
                        pairs = [restore(*p, arm, True) for p in pairs]
                    self.assertEqual(sum(bool(r["answers"]) for r in data.rows), 1)
                    before = target.clone()
                    original = None
                    for pair, enabled in zip(pairs, modes, strict=True):
                        net = pair[0]
                        seen = []
                        meter = Meter(net.cfg)
                        result = measured(req, enabled, seen)(
                            pair, True, meter, cfg, (data, target), step
                        )
                        if original is None:
                            original = result, meter.calls
                        else:
                            exact(original, (result, meter.calls), "scores, calls, grads and AdamW")
                        exact(before, target, "teacher unchanged")
                        self.assertEqual(len(seen), 4)
                        for phase in ("forward", "backward"):
                            self.assertEqual(meter.calls[phase]["erfinv"], 4 * cuts * noisy)
                        for counts, values in seen:
                            copies = 1 if enabled else 2 * cuts
                            self.assertEqual(len(values), 2 * cuts * rounds)
                            self.assertEqual(len({v.data_ptr() for v in values}), rounds * copies)
                            self.assertFalse(any(v.requires_grad for v in values))
                            exact(torch.stack(values), expected.repeat(2 * cuts, 1), "clock inputs")
                            if enabled is not None:
                                self.assertEqual(
                                    counts,
                                    row_clock.Counts(
                                        forward=cuts * rounds,
                                        replay=cuts * rounds,
                                        gaussians=2 * cuts * noisy,
                                        clock_builds=copies * rounds,
                                        seed_builds=copies * noisy,
                                    ),
                                )
                        self.assertNotIn("forward", vars(net.refiner))
                        self.assertNotIn("forward", vars(net.refiner.cells[0]))
                        self.assertIsNone(net._lease)


class Guards(TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.net = request("D2", 256).make()

    def test_scope_cleanup_and_expiry(self):
        net = self.net
        with self.assertRaisesRegex(ValueError, "fresh state_device"):
            with row_clock.reuse(net):
                self.fail()
        with self.assertRaisesRegex(ValueError, "incomplete row"):
            with row_clock.row_scope(net):
                pass
        cell = net.refiner.cells[0]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with state_device.row_scope(net), row_clock.reuse(net):
                with self.assertRaisesRegex(ValueError, "unmodified"):
                    with row_clock.reuse(net):
                        self.fail()
                expired = cell.forward.keywords["clock_input"]
                raise RuntimeError("stop")
        self.assertNotIn("forward", vars(cell))
        self.assertNotIn("forward", vars(net.refiner))
        self.assertIsNone(net._lease)
        with self.assertRaisesRegex(ValueError, "live BF16"):
            expired(torch.zeros(1), math.pi / 2)

    def test_seed_offsets_and_mutation(self):
        # Isolate the original counter arithmetic on two cuts and their reverse replay.
        net = self.net
        with self.assertRaisesRegex(ValueError, "mutated row constant"):
            with state_device.row_scope(net), row_clock.reuse(net):
                row = net.refiner.cells[0].forward.keywords["clock_input"].__self__
                native = refinement.gaussian
                cached = bind(native, row_seeds=row.row_seeds)
                net._lease.entered = True
                x = torch.zeros((1, 2, 32, 8))
                seed = [2**32 - 1]
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    for replay, offsets in ((False, (0, 2)), (True, (2, 0))):
                        net._lease.forward_done = net._lease.ce_backward = replay
                        for offset in offsets:
                            exact(cached(x, seed, offset), native(x, seed, offset), "noise")
                    self.assertEqual(row.counts.seed_builds, 1)
                    with self.assertRaisesRegex(ValueError, "seed changed"):
                        cached(x, [11], 0)
                    row.values["seed"][0].add_(0)
                    cached(x, seed, 0)
        self.assertIsNone(net._lease)
