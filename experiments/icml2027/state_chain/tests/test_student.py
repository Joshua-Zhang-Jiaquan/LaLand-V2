"""Single-process generated comparisons against the existing CPU baselines."""

from contextlib import contextmanager
from unittest import TestCase
import torch

from confirmation_training.binding import bind
import state_chain as chain
from state_chain import probe
import state_empty
from state_joint import audit
from state_loop import model
from state_tile import probe as tile
from stream_cast.replay import exact, gradients


def check_arm(arm):
    # Exercise original checked row order, replay, normalization, clipping,
    # per-row gradients, in-memory checkpoint and strict AdamW restore.
    cfg = audit.settings(arm)
    baseline = audit.machine
    ordered = bind(baseline, make=chain.make)
    tested = bind(audit._step, _row=bind(audit._row, row_scope=chain.row_scope))
    factories = (baseline, ordered)
    pairs = [factory(arm, True) for factory in factories]
    for step in (1, 2):
        if step == 2:
            pairs = [
                bind(audit.reference.restore, machine=factory)(*pair, arm, True)
                for pair, factory in zip(pairs, factories, strict=True)
            ]
        exact(*map(audit._registration, pairs), "registration")
        exact(*(dict(net.named_buffers()) for net, _ in pairs), "teacher basis")
        exact(*(net.state_dict() for net, _ in pairs), "initial or restored state")
        sample = audit.fixture(step)
        saved = sample[1].clone()
        values = [
            run(pair, True, audit.CounterMode(pair[0].cfg), cfg, sample, step)
            for run, pair in zip((audit._step, tested), pairs, strict=True)
        ]
        exact(*values, "row outputs, replay, gradients, clipping, weights, moments")
        exact(saved, sample[1], "teacher")
        del values


class Student(TestCase):
    def test_updates(self):
        self.assertEqual(torch.get_num_threads(), 1)
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                check_arm(arm)

    def test_order_and_work(self):
        comparison = probe.compare()
        for name, edges in (("linked", 3), ("ordinary", 5)):
            direct = comparison[name]["direct"]
            tied = comparison[name]["tied"]
            self.assertGreater(comparison[name]["ce_only"]["changed"], 0)
            self.assertEqual(tied["changed"], 0)
            self.assertEqual(tied["active_copies"], 1)
            self.assertEqual(direct["full_adds"] - tied["full_adds"], edges - 1)
            self.assertEqual(tied["active_adds"], edges - 1)
            self.assertEqual(direct["active_copies"], edges)
            self.assertEqual(tied["fresh_result_bytes"], direct["fresh_result_bytes"])
            self.assertEqual(
                direct["explicit_copy_bytes"] - tied["explicit_copy_bytes"], 6144 * (edges - 1)
            )

    def test_trailing_empty(self):
        sample = audit.fixture(2)
        data = sample[0]
        data.rows[0]["answers"] = [(32, 35), (96, 100), (128, 132)]
        data.mask[0].zero_()
        for a, b in data.rows[0]["answers"]:
            data.mask[0, a:b] = True
        control, original, _ = probe.gradients_for("direct", sample, 0)
        actual, table, counts = probe.gradients_for("tied", sample, 0)
        exact(control, actual, "empty tail")
        exact(original, table, "empty tail table")
        # Two empty trailing cuts still contribute tied embedding gradients.
        self.assertEqual(counts["active_copies"], 0)
        self.assertEqual(counts["active_adds"], 3)

    def test_multiple_tiles(self):
        # Only the existing state_tile generated fixture has segments longer
        # than the registered 256-target tile. Keep its own dispatcher.
        install = bind(chain._install, _Student=tile._Tiny)
        scope = contextmanager(bind(chain.row_scope.__wrapped__, _Student=tile._Tiny))
        data = tile.Generated()
        cfg = audit.settings("D2")
        direct = tile.student("D2", 256)
        tied = install(tile.student("D2", 256), "tied")
        batch = audit.objective.Batch.from_rows(data.rows, tile.WIDTH)
        for i, tiles in ((1, 5), (3, 3)):
            row, mask, seeds = audit.objective.inputs(data, 0, [i], 1, torch.device("cpu"), cfg)
            values = []
            for net, open_row in ((direct, state_empty.row_scope), (tied, scope)):
                net.zero_grad(set_to_none=True)
                with open_row(net) as counts:
                    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                        output = net(
                            *row, segment=512, group=2, teacher=data.teacher[i : i + 1], seeds=seeds
                        )
                        loss, stats = audit.objective.combine(output, mask, batch, cfg, 1)
                    loss.backward()
                self.assertEqual((counts.forward, counts.replay), (tiles, tiles))
                values.append(([x.detach() for x in (*output, loss, stats)], gradients(net)))
            exact(*values, "multi-tile order")

    def test_guard_cleanup(self):
        net = chain.make("P1")
        with (
            self.assertRaisesRegex(ValueError, "one idle"),
            chain.row_scope(net),
            chain.row_scope(net),
        ):
            pass
        self.assertIsNone(net._lease)
        self.assertIsNone(chain._active.get())
        with self.assertRaises(ValueError):
            net.table(torch.arange(5))
        with self.assertRaises(ValueError):
            chain.make("P1", order="mixed")
