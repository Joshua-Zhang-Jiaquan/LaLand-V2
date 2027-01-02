"""All observations are artificial. No pilot document or archived score is read."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from archive_calibration import measure as calibrated
from backoff_state import EMPTY
from calibrated_cache import State
from remote_value import measure as old, stats as old_stats
from short_reader_262.index import _rows
from remote_abstain import (
    CONTROLS,
    CUT,
    START,
    decisions,
    header,
    observe,
    run,
    shares,
    stats,
    table,
)


def forecast(op, row=(), group=EMPTY, state=None):
    state = state or State()
    return shares.predict(state.predict(row, group, 128), op, row, group, 128)


class Shares(unittest.TestCase):
    def test_exact_longest_tie_duplicate_crossing_and_both_boundaries(self):
        op = np.arange(40, dtype=np.uint32)
        row = ((40, 19, 7), (39, 39, 7), (20, 20, 7), (6, 6, 5))
        f = forecast(op, row)
        self.assertEqual([v.position for v in f.votes], [40, 39, 20])
        self.assertEqual([v.replacement for v in f.votes], [19, 19, 0])
        self.assertEqual(dict(f.abstain.atoms), {19: f.fraction / 3})
        self.assertAlmostEqual(f.abstain.base, f.intact.base + 2 * f.fraction / 3)
        self.assertAlmostEqual(dict(f.rotate.atoms)[19], 2 * f.fraction / 3)
        self.assertEqual(f.rotate, old.forecasts(State(), op, row, EMPTY, 128)[0][3].predictive)
        self.assertLess(shares.score(f, 19, 7.0)[0][1], shares.score(f, 19, 7.0)[0][0])

    def test_short_preserves_distinct_count_weights_after_collision(self):
        op = np.arange(40, dtype=np.uint32)
        op[30] = 7
        group = (((55, 2),), ((54, 7), (10, 10)), ())
        f = forecast(op, group=group)
        # Only the earlier comparator changes the 50/50 weight to 1/3 vs 2/3.
        old_rotation = old.forecasts(State(), op, (), group, 128)[0][3]
        self.assertAlmostEqual(dict(old_rotation.atoms)[2], f.fraction / 3)
        self.assertAlmostEqual(dict(f.rotate.atoms)[2], f.fraction / 2)
        self.assertAlmostEqual(dict(f.rotate.atoms)[7], f.fraction / 2)
        self.assertAlmostEqual(dict(f.abstain.atoms)[7], f.fraction / 4)
        self.assertAlmostEqual(dict(f.abstain.atoms)[2], f.fraction / 2)
        self.assertAlmostEqual(f.abstain.base, f.intact.base + f.fraction / 4)
        # Changing this count can affect an untouched local word in the prior
        # diagnostic. At fixed shares its probability is identical.
        self.assertEqual(f.rotate.loss(2, 7.0), f.intact.loss(2, 7.0))

    def test_short_earlier_list_entirely_remote_and_repeated_position(self):
        op = np.arange(40, dtype=np.uint32)
        group = (((10, 10),), ((52, 1), (10, 10)), ((56, 1), (55, 1), (10, 10)))
        f = forecast(op, group=group)
        amounts = [sum(v.mass for v in f.votes if v.channel == k) / f.fraction for k in (1, 2, 3)]
        np.testing.assert_allclose(amounts, [0.2, 0.2, 0.6])
        self.assertEqual(sum(v.position == 10 for v in f.votes), 3)
        self.assertAlmostEqual(dict(f.abstain.atoms)[1], 0.5 * f.fraction)
        self.assertAlmostEqual(dict(f.rotate.atoms)[30], 0.5 * f.fraction)
        # Ineligible lists must not reopen after removing the leading list.
        self.assertEqual(set(dict(f.abstain.atoms)), {1})
        group = (((10, 10),), (), ((15, 15),))
        f = forecast(op, group=group)
        self.assertEqual(f.abstain.base, 1.0)
        self.assertEqual(f.abstain.atoms, ())
        self.assertEqual(shares.score(f, 4, 1000.0)[0][1], 1000.0)

    def test_generated_probability_vectors_and_target_identity(self):
        rng = np.random.default_rng(274)
        state = State()
        for j in range(85):
            op = rng.integers(0, 16, size=40, dtype=np.uint32)
            visible = np.r_[op, rng.integers(0, 16, size=88, dtype=np.uint32)]

            def part():
                ps = sorted(
                    map(
                        int, rng.choice(np.arange(17, 128), size=rng.integers(0, 5), replace=False)
                    ),
                    reverse=True,
                )
                return tuple((p, int(visible[p])) for p in ps)

            row = tuple((p, x, int(rng.integers(4, 9))) for p, x in part()) if j % 2 else ()
            group = EMPTY if row else tuple(part() for _ in range(3))
            f = forecast(op, row, group, state)
            base = rng.dirichlet(np.ones(16))
            dense = np.stack([(1 - f.fraction) * base] * 3)
            for v in f.votes:
                dense[0, v.word] += v.mass
                if v.remote:
                    dense[1] += v.mass * base
                else:
                    dense[1, v.word] += v.mass
                dense[2, v.replacement] += v.mass
            np.testing.assert_allclose(dense.sum(1), 1.0, rtol=0, atol=1e-14)
            expected = np.array([shares.score(f, y, float(-np.log(base[y])))[0] for y in range(16)])
            np.testing.assert_allclose(expected, -np.log(dense.T), rtol=0, atol=2e-12)
            y = int(rng.integers(16))
            _, state = state.predict(row, group, 128).observe(y, float(-np.log(base[y])))

    def test_ineligible_and_unchanged_values(self):
        op = np.arange(40, dtype=np.uint32)
        for row, group in [
            ((), EMPTY),
            (((80, 4, 5), (11, 11, 4)), EMPTY),
            ((), ((), ((77, 1),), ())),
        ]:
            f = forecast(op, row, group)
            self.assertEqual(f.intact, f.abstain)
            self.assertEqual(f.intact, f.rotate)
        op[20:] = op[:20]
        f = forecast(op, ((10, 10, 4),))
        self.assertEqual(f.intact, f.rotate)
        self.assertNotEqual(f.intact, f.abstain)
        with self.assertRaises(ValueError):
            forecast(op, ((10, 9, 4),))
        with self.assertRaises(ValueError):
            forecast(op, ((128, 1, 4),))
        with self.assertRaises(ValueError):
            forecast(op[:-1])


def trace(op, labels, native, rows, groups):
    # Generated parent convention with a recent forecast entirely on the native channel.
    baseline = np.stack((native, native))
    support = np.zeros_like(baseline, dtype=bool)
    state = State()
    for j, (row, group) in enumerate(zip(rows, groups, strict=True)):
        f = state.predict(row, group, 128 + j)
        baseline[0, j], state = f.observe(labels[j], float(native[j]))
        support[0, j] = labels[j] in dict(f.atoms)
    records = []
    source = observe.observe(
        records, op, labels, native, rows, groups, baseline, support, start=128
    )
    return records[0], source


def panel(idle=False):
    examples, parents = [], []
    for i in range(4):
        opening = np.arange(40, dtype=np.uint32)
        native = np.full(256, 4.0 + i)
        rows, groups, labels = [()] * 256, [EMPTY] * 256, [5] * 256
        if not idle:
            rows[:2] = [((14, 14, 7), (12, 12, 4)), ((65, 1, 4),)]
            groups[2] = (((80, 17),), ((55, 32), (12, 12)), ())
            groups[3] = (((80, 15), (15, 15)), (), ())
            groups[4] = (((80, 1), (13, 13)), (), ())
            groups[5] = ((), (), ((17, 17),))
            labels[:6] = [34 if i == 2 else 14, 1, 32 if i == 3 else 12, 15, 1, 5]
        trial, previous = trace(opening, labels, native, rows, groups)
        examples.append(trial)
        parents.append(previous)
    order = [(i // 2) % 4 for i in range(40)]
    prior = old_stats.summarize([parents[i] for i in order])
    prior.update(
        implementation="1" * 64,
        arm="fixture",
        step=11778,
        positions=10**10,
        seed=42,
        width=524288,
        opening=CUT,
        pairs=20,
        targets=10240,
        split="synthetic",
        population="constructed",
        select=False,
        numpy=np.__version__,
        draws=10000,
        rotation=CUT // 2,
        minimum_lag=START - CUT + 1,
    )
    result = dict(header(prior), **stats.summarize([examples[i] for i in order]))
    return prior, result


class Replay(unittest.TestCase):
    def test_forward_only_on_verified_prefix_and_state_carry(self):
        rng = np.random.default_rng(52)
        prefix = rng.integers(0, 7, size=128, dtype=np.uint32)
        prefix[35:40] = [10, 11, 12, 13, 9]
        prefix[-4:] = [10, 11, 12, 13]
        donor = np.arange(40, dtype=np.uint32) + 100
        y = rng.integers(0, 7, size=256, dtype=np.uint32)
        y[0] = 9
        native = np.linspace(3.0, 100.0, 256)

        def run_one(target, loss):
            streams = [_rows(np.r_[a, prefix[40:], target]) for a in (prefix[:40], donor)]
            lists = calibrated._lists(prefix, donor, target.tolist(), streams, 40)[0]
            return trace(prefix[:40], target.tolist(), loss, *lists)

        before, parent = run_one(y, native)
        y[113:] += 90
        native[113:] += 900.0
        after, _ = run_one(y, native)
        np.testing.assert_array_equal(before.loss[:, :113], after.loss[:, :113])
        np.testing.assert_array_equal(before.events["mass"][:114], after.events["mass"][:114])
        np.testing.assert_array_equal(before.loss[[0, 4]], parent.loss[[0, 1]])
        self.assertLess(max(before.audit.values()), 2e-10)

    def test_parent_observer_copies_nonlocal_hook(self):
        traces, parents = [], []
        instrumented = observe.observer(traces).__globals__["observer"](parents)
        hook = instrumented.__globals__["capture"].__globals__["one"]
        self.assertIs(observe.replay.observer.__globals__["episode"], old.episode)
        self.assertIsNot(hook.__globals__, observe.replay.observer.__globals__)
        prefix = np.zeros(START, dtype=np.uint32)
        prefix[:15] = np.arange(15)
        prefix[-4:] = prefix[10:14]
        prefix[CUT // 2 + 14] = 99
        donor = prefix[:CUT].copy()
        labels = (14,) + tuple(range(401, 656))
        rows = [((14, 14, 4),)] + [()] * 255
        groups = [EMPTY] * 256
        views = [(rows, groups), ([()] * 256, groups), (rows, groups)]
        native = np.full(256, 4.0)
        record = (labels, native, None, (prefix[:CUT], donor))
        adaptive = calibrated.analysis.episode(native, labels, rows, groups, CUT)[0][0]
        args = (prefix, donor, record, native, adaptive)

        def generated(*unused):
            return views

        # The code under test copied this globals dictionary. No historical
        # module, archive or actual lookup table participates in the fixture.
        hook.__globals__["measure"] = SimpleNamespace(one=calibrated.one, _lists=generated)
        output = hook(*args)
        expected = observe.bind(calibrated.one, _lists=generated)(*args)
        self.assertEqual(len(traces), 1)
        self.assertEqual(len(parents), 1)
        np.testing.assert_array_equal(output[0], expected[0])
        np.testing.assert_array_equal(output[1], expected[1])
        self.assertEqual(output[2:], expected[2:])
        self.assertGreater(traces[0].loss[3, 0], traces[0].loss[0, 0])
        self.assertEqual(traces[0].loss[3, 0], 4.0)
        self.assertIs(observe.replay.observer.__globals__["episode"], old.episode)


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior, cls.data = panel()

    def test_joint_resampling_and_separate_primary_gate(self):
        matrix = np.random.default_rng(938).normal(size=(20, 6))
        matrix[:, 4:] = matrix[:, :2] + matrix[:, 2:4]
        d = stats.paired(matrix)
        rng = np.random.default_rng(42)
        a = rng.integers(10, size=(10000, 10))
        b = rng.integers(10, size=(10000, 10)) + 10
        boot = np.stack(
            [(matrix[a, i].mean(1) + matrix[b, i].mean(1)) / 2 for i in range(6)], axis=1
        )
        scale = boot.std(0, ddof=1)
        critical = np.quantile((abs(boot - matrix.mean(0)) / scale).max(1), 0.95)
        self.assertAlmostEqual(d["critical"], critical, places=12)
        for i, k in enumerate(CONTROLS):
            e = d["contrasts"][k]
            np.testing.assert_allclose(
                e["band95"], matrix[:, i].mean() + critical * scale[i] * np.array([-1, 1])
            )
            np.testing.assert_allclose(e["ci95"], np.quantile(boot[:, i], [0.025, 0.975]))
        e = {k: dict(scale=0.1, band95=[-1.0, 1.0]) for k in CONTROLS}
        e["short_rotate"]["band95"] = [0.1, 0.2]
        self.assertFalse(decisions(e)["short_utility"])
        e["short_abstain"]["band95"] = [0.1, 0.2]
        self.assertTrue(decisions(e)["short_utility"])
        e["short_abstain"]["scale"] = 0.0
        self.assertFalse(decisions(e)["short_utility"])

    def test_support_and_resource_decomposition(self):
        x = table.reconcile(self.data, self.prior)
        report = x["activity"]["short"]
        self.assertEqual(report["eligible"], 160)
        self.assertEqual(report["votes"], 160)
        self.assertEqual(report["cells"]["overlap"]["count"], 40)
        self.assertEqual(report["cells"]["neither"]["count"], 40)
        self.assertAlmostEqual(report["per_target"]["mean"], report["per_eligible"] * 160 / 10240)
        self.assertEqual(report["by_length"]["exact"]["mean"], 0.0)
        self.assertEqual(x["sensitivity"]["count"], 40)
        self.assertNotEqual(
            x["sensitivity"]["rotate"]["mean"], x["sensitivity"]["original"]["mean"]
        )
        for k in ("neither", "local_only"):
            cell = report["cells"][k]
            self.assertEqual(cell["benefit"], 0.0)
            self.assertLess(cell["cost"], 0.0)
        for which in ("rotate", "abstain"):
            combined, exact, short = [
                x["contrasts"][gate + "_" + which]["mean"] for gate in ("both", "exact", "short")
            ]
            self.assertAlmostEqual(combined, exact + short)
        self.assertEqual(x["audit"]["interaction"], dict(abstain=0.0, rotate=0.0))

    def test_no_eligible_positions(self):
        prior, result = panel(idle=True)
        table.reconcile(result, prior)
        self.assertEqual(result["critical"], 0.0)
        self.assertFalse(result["decision"]["short_utility"])
        self.assertIsNone(result["activity"]["both"]["per_eligible"])
        self.assertEqual(result["contrasts"]["exact_rotate"]["tied"], 20)

    def test_table_and_independent_digest(self):
        raw = json.dumps(self.data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        pin = sha256(raw.encode()).hexdigest()
        with TemporaryDirectory() as folder, patch.object(table, "parent", return_value=self.prior):
            path = Path(folder) / "fixture.json"
            path.write_text(raw)
            rendered = table.render(path, pin)
            self.assertEqual(rendered, table.render(path, pin))
            self.assertIn(pin, rendered)
            with self.assertRaises(ValueError):
                table.verify(path, "0" * 64)
            raw = '{"activity":{},' + raw[1:]
            path.write_text(raw)
            with self.assertRaises(ValueError):
                table.verify(path, sha256(raw.encode()).hexdigest())
        with (
            patch.object(run, "parent", return_value=self.prior),
            patch.object(run, "observer", return_value=lambda **kwargs: dict(self.prior)),
        ):
            with self.assertRaisesRegex(ValueError, "changed parent"):
                run.run()

    def test_bad_aggregate_rejected(self):
        for path in (
            "parent",
            "implementation",
            "design",
            "decision.short_utility",
            "critical",
            "contrasts.short_rotate.mean",
            "levels.exact_abstain.mean",
            "contrasts.both_rotate.support.neither.count",
            "contrasts.exact_rotate.trimmed",
            "activity.both.votes",
            "activity.short.by_length.exact.mean",
            "activity.exact.per_eligible",
            "activity.short.cells.neither.cost",
            "sensitivity.count",
            "sensitivity.rotate.mean",
            "audit.ledger",
            "audit.interaction.rotate",
        ):
            with self.subTest(path=path):
                record = deepcopy(self.data)
                parts = path.split(".")
                block = record
                for name in parts[:-1]:
                    block = block[name]
                key = parts[-1]
                oldval = block.get(key)
                if type(oldval) is bool:
                    block[key] = not oldval
                elif type(oldval) in (int, float):
                    block[key] += 1
                else:
                    block[key] = "bad"
                with self.assertRaises(ValueError):
                    table.reconcile(record, self.prior)
        invalid = deepcopy(self.data)
        invalid["raw_ids"] = []
        with self.assertRaises(ValueError):
            table.reconcile(invalid, self.prior)


if __name__ == "__main__":
    unittest.main()
