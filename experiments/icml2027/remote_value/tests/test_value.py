"""Generated integer fixtures only. No model, endpoint scores or development inputs."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from archive_calibration import measure as previous, stats as prior_stats
from backoff_state import EMPTY
from calibrated_cache import State
from short_reader_262.index import _rows
from remote_value import CONTROLS, CUT, START, header, measure, run, stats, table


def _episode(opening, labels, native, rows, groups):
    """Intact calibration from the parent. The recent control is idle in this fixture."""
    state = State()
    loss = np.stack((native, native))
    support = np.zeros_like(loss, dtype=bool)
    for j, (row, group) in enumerate(zip(rows, groups, strict=True)):
        f = state.predict(row, group, 128 + j)
        loss[0, j], state = f.observe(labels[j], float(native[j]))
        support[0, j] = labels[j] in dict(f.atoms)
    return measure.episode(opening, labels, native, rows, groups, loss, support, start=128)


class Lookup(unittest.TestCase):
    def test_boundary_order_duplicates_and_losing_posting(self):
        opening = np.arange(40, dtype=np.uint32)
        row = ((40, 19, 7), (39, 39, 7), (20, 20, 7), (11, 11, 5))
        state = State()
        paths, counts, new = measure.forecasts(state, opening, row, EMPTY, 128)
        self.assertEqual(new, (((40, 19, 7), (39, 19, 7), (20, 0, 7), (11, 31, 5)), EMPTY))
        intact, exact, short, both = paths
        self.assertIs(exact.prior, state)
        self.assertEqual(short, intact)
        self.assertEqual(exact, both)
        self.assertEqual(exact.histogram, ((0, 1 / 3), (19, 2 / 3)))
        self.assertEqual((counts["votes"], counts["selected"]), (4, 3))
        self.assertEqual((counts["remote"], counts["selected_remote"]), (3, 2))
        self.assertEqual(state.step, 0)
        # A remote posting can rotate without winning or changing the distribution.
        paths, work, _ = measure.forecasts(state, opening, ((50, 6, 9), (12, 12, 4)), EMPTY, 128)
        self.assertEqual(work["changed_remote"], 1)
        self.assertEqual(work["eligible"], 0)
        self.assertTrue(all(f == paths[0] for f in paths))
        # Swapping two equally weighted values can also leave the histogram intact.
        paths, work, _ = measure.forecasts(state, opening, ((39, 39, 4), (19, 19, 4)), EMPTY, 128)
        self.assertEqual((work["eligible"], work["changed_selected"], work["changed"]), (1, 2, 0))
        self.assertEqual(paths[0], paths[3])

    def test_short_distinct_type_confound(self):
        opening = np.arange(40, dtype=np.uint32)
        opening[30] = 7
        dual = ((54, 7), (10, 10))
        for groups, weighted in [(((), dual, ()), 0), ((((55, 2),), dual, ()), 1)]:
            paths, c, _ = measure.forecasts(State(), opening, (), groups, 128)
            self.assertEqual((c["distinct"], c["weight"]), (1, weighted))
            self.assertEqual(paths[0], paths[1])
            self.assertEqual(paths[2], paths[3])
            self.assertEqual(paths[0].base, paths[2].base)
            self.assertNotEqual(paths[0].histogram, paths[2].histogram)
            if weighted:
                self.assertAlmostEqual(dict(paths[0].histogram)[2], 1 / 2)
                self.assertAlmostEqual(dict(paths[2].histogram)[2], 1 / 3)
        paths, c, _ = measure.forecasts(State(), opening, (), EMPTY, 128)
        self.assertEqual(c["gate"], -1)
        self.assertEqual(c["active"], 0)
        self.assertTrue(all(f.loss(66, 19.0) == 19.0 for f in paths))

    def test_rejections(self):
        opening = np.arange(40, dtype=np.uint32)
        invalid = [
            (opening, ((10, 8, 4),), EMPTY),  # incorrect value
            (opening[:39], (), EMPTY),  # asymmetric halves
            (opening, ((128, 8, 4),), EMPTY),  # forecast successor
            (opening, ((15, 15, 4), (16, 16, 4)), EMPTY),
            (opening, ((15, 15, 4),), (((6, 6),), (), ())),
            (np.arange(130, dtype=np.uint32), (), EMPTY),
        ]
        for x, row, group in invalid:
            with self.assertRaises(ValueError):
                measure.forecasts(State(), x, row, group, 128)

    def test_only_intact_state_is_carried_across_blocks(self):
        opening = np.arange(40, dtype=np.uint32)
        row = ((14, 14, 5),)
        native = np.full(34, 12.0)
        trace = _episode(opening, [14] * 34, native, [row] * 34, [EMPTY] * 34)
        # If the rotating control adapted independently, repeated misses would
        # reduce its copy weight. The intact state learns the opposite.
        self.assertGreater(trace.loss[1, 32], trace.loss[1, 0] + 1.0)
        self.assertLess(trace.loss[0, 32], trace.loss[0, 0])
        self.assertTrue(np.array_equal(trace.loss[1], trace.loss[3]))
        self.assertTrue(np.array_equal(trace.loss[0], trace.loss[2]))
        tampered = trace.loss[[0, 4]].copy()
        tampered[0, 9] += 1e-10
        with self.assertRaises(ValueError):
            measure.episode(
                opening,
                [14] * 34,
                native,
                [row] * 34,
                [EMPTY] * 34,
                tampered,
                trace.support[[0, 4]],
                start=128,
            )

    def test_against_generated_verified_prefix_and_future_changes(self):
        rng = np.random.default_rng(52)
        prefix = rng.integers(0, 7, size=128, dtype=np.uint32)
        prefix[35:40] = [10, 11, 12, 13, 9]
        prefix[-4:] = [10, 11, 12, 13]
        donor = np.arange(40, dtype=np.uint32) + 100
        labels = rng.integers(0, 7, size=256, dtype=np.uint32)
        labels[0] = 9
        native = np.linspace(3.0, 100.0, 256)

        def capture(sequence, base):
            streams = [_rows(np.r_[a, prefix[40:], sequence]) for a in (prefix[:40], donor)]
            checked = previous._lists(prefix, donor, sequence.tolist(), streams, 40)
            views = [
                previous._episode(base, sequence.tolist(), *lists, 128, 40) for lists in checked[:2]
            ]
            loss = np.stack([item[0] for item in views])
            support = np.stack([item[1] for item in views])
            trace = measure.episode(
                prefix[:40], sequence.tolist(), base, *checked[0], loss, support, start=128
            )
            return trace, checked[0]

        trace, lists = capture(labels, native)
        self.assertGreater(trace.loss[1, 0], trace.loss[0, 0])
        changed, shifted = labels.copy(), native.copy()
        changed[115:] += 60
        shifted[115:] += 900.0
        other, changed_lists = capture(changed, shifted)
        for first, second in zip(lists, changed_lists, strict=True):
            self.assertEqual(first[:116], second[:116])
        np.testing.assert_array_equal(trace.loss[:, :115], other.loss[:, :115])
        np.testing.assert_array_equal(trace.support[:, :115], other.support[:, :115])
        self.assertLess(trace.audit, 2e-10)
        self.assertLess(other.audit, 2e-10)


def panel(empty=False):
    examples, archives = [], []
    for i in range(4):
        opening = np.arange(40, dtype=np.uint32)
        native = np.full(256, 4.0 + i)
        rows, groups, y = [()] * 256, [EMPTY] * 256, [5] * 256
        if not empty:
            rows[:2] = [((14, 14, 7), (12, 12, 4)), ((65, 1, 4),)]
            groups[2] = (((80, 17),), ((55, 32), (12, 12)), ())
            y[:3] = [34 if i == 2 else 14, 1, 32 if i == 3 else 12]
        trace = _episode(opening, y, native, rows, groups)
        examples.append(trace)
        # Build the correct calibrated reference through its own aggregate.
        c = trace.events
        counts = {}
        for value, name in enumerate(("exact", "short")):
            chosen = c["gate"] == value
            counts[name] = int(chosen.sum())
            counts[name + "_votes"] = int(c["votes"][chosen].sum())
            counts[name + "_supported"] = int(trace.support[0, chosen].sum())
        counts.update(
            ties_kept=int(c["selected"][c["gate"] == 0].sum()),
            opening_votes=int(c["remote"].sum()),
            crossing_votes=0,
        )
        blank = dict.fromkeys(counts, 0)
        x = np.stack([native, native, trace.loss[0], native, native])
        flags = trace.support[[0, 4, 4]]
        archives.append((x, flags, [counts, blank, blank], np.zeros((3, 5))))
    order = [((i // 2) % 4) for i in range(40)]
    prior = prior_stats.summarize([archives[i] for i in order])
    prior.update(
        implementation="1" * 64,
        arm="fixture",
        step=11778,
        positions=10**10,
        seed=42,
        width=524288,
        opening=258048,
        pairs=20,
        targets=10240,
        split="synthetic",
        population="constructed",
        select=False,
        numpy=np.__version__,
        draws=10000,
    )
    data = dict(header(prior), **stats.summarize([examples[i] for i in order]))
    return prior, data


class Evidence(unittest.TestCase):
    def test_bounds_and_joint_resampling(self):
        matrix = np.random.default_rng(92).standard_normal((20, 4))
        matrix[:, 2] = matrix[:, 0] + matrix[:, 1]
        d = stats.paired(matrix)
        rng = np.random.default_rng(42)
        # Direct integer draws in the same order, without the frequency matrices.
        a = rng.integers(10, size=(10000, 10))
        b = rng.integers(10, size=(10000, 10)) + 10
        out = np.stack(
            [(matrix[a, i].mean(1) + matrix[b, i].mean(1)) / 2 for i in range(4)], axis=1
        )
        sigma = out.std(0, ddof=1)
        critical = np.quantile((abs(out - matrix.mean(0)) / sigma).max(1), 0.95)
        self.assertAlmostEqual(critical, d["critical"], places=12)
        for j, k in enumerate(CONTROLS):
            e = d["contrasts"][k]
            np.testing.assert_allclose(
                e["band95"], matrix[:, j].mean() + sigma[j] * critical * np.array([-1, 1])
            )
            np.testing.assert_allclose(e["ci95"], np.quantile(out[:, j], [0.025, 0.975]))

    def test_verified_synthetic_evidence_and_table(self):
        prior, data = panel()
        table.reconcile(data, prior)
        self.assertEqual(data["no_gate"], 40 * 253)
        self.assertEqual(data["activity"]["exact"]["counts"]["eligible"], 40)
        self.assertEqual(data["activity"]["both"]["counts"]["selected_remote"], 80)
        self.assertEqual(data["confounds"]["weight"]["count"], 40)
        self.assertEqual(data["audit"]["max_interaction"], 0.0)
        self.assertAlmostEqual(
            data["contrasts"]["exact"]["mean"] * 256,
            data["activity"]["exact"]["conditional"]["eligible"],
        )
        raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
        expected = sha256(raw.encode()).hexdigest()
        with TemporaryDirectory() as folder, patch.object(table, "parent", return_value=prior):
            path = Path(folder) / "fixture.json"
            path.write_text(raw)
            rendered = table.render(path, expected)
            self.assertEqual(rendered, table.render(path, expected))
            self.assertIn(expected, rendered)
            with self.assertRaises(ValueError):
                table.verify(path, "0" * 64)
            duplicated = '{"audit": {}, ' + raw[1:]
            path.write_text(duplicated)
            with self.assertRaises(ValueError):
                table.verify(path, sha256(duplicated.encode()).hexdigest())

    def test_no_effect_all_sites(self):
        prior, data = panel(empty=True)
        table.reconcile(data, prior)
        self.assertEqual(data["critical"], 0.0)
        self.assertEqual(data["no_gate"], 10240)
        self.assertIsNone(data["activity"]["both"]["conditional"]["eligible"])
        for name in CONTROLS:
            self.assertEqual(data["decision"][name], "unresolved")
        self.assertFalse(data["decision"]["joint"])

    def test_tamper_checks(self):
        prior, data = panel()
        for path in (
            "design",
            "implementation",
            "parent",
            "critical",
            "no_gate",
            "decision.joint",
            "activity.short.counts.selected",
            "activity.both.conditional.eligible",
            "activity.exact.counts.changed_remote",
            "contrasts.recent.median",
            "contrasts.exact.band95",
            "contrasts.short.support.neither.count",
            "levels.exact.mean",
            "audit.max_interaction",
            "confounds.weight.count",
            "audit.error",
            "contrasts.short.trimmed",
        ):
            with self.subTest(path=path):
                bad = deepcopy(data)
                parts = path.split(".")
                block = bad
                for k in parts[:-1]:
                    block = block[k]
                k = parts[-1]
                value = block[k]
                block[k] = (
                    not value
                    if type(value) is bool
                    else 999 if isinstance(value, (int, float)) else ""
                )
                with self.assertRaises(ValueError):
                    table.reconcile(bad, prior)
        bad = deepcopy(data)
        bad["raw_ids"] = [1]
        with self.assertRaises(ValueError):
            table.reconcile(bad, prior)

    def test_observer_passes_back_exact_parent_output(self):
        # Exercise the frozen parent's full-width document adapter with supplied
        # synthetic verified lists. No documents or authentic scores are opened.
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
        adaptive = previous.analysis.episode(native, labels, rows, groups, CUT)[0][0]
        args = (prefix, donor, record, native, adaptive)

        def generated(*unused):
            return views

        reference = run.bind(previous.one, _lists=generated)(*args)
        traces = []
        observer = run.observer(traces).__globals__["capture"].__globals__["one"]
        with patch.object(run, "measure", SimpleNamespace(one=previous.one, _lists=generated)):
            observed = observer(*args)
        for i in (0, 1):
            np.testing.assert_array_equal(reference[i], observed[i])
        self.assertEqual(reference[2:], observed[2:])
        self.assertEqual(len(traces), 1)
        self.assertGreater(traces[0].loss[1, 0], traces[0].loss[0, 0])
        np.testing.assert_array_equal(traces[0].loss[[0, 4]], reference[0][2:4])

    def test_private_bindings_and_bad_receipt_before_release(self):
        attached = run.observer([])
        self.assertIsNot(attached.__globals__, run.replay.run.__globals__)
        self.assertIsNot(attached.__globals__["capture"], run.replay.capture)
        self.assertIs(run.replay.capture.__globals__["one"], previous.one)
        self.assertIsNot(attached.__globals__["capture"].__globals__["one"], previous.one)
        prior, _ = panel()
        with (
            patch.object(run, "parent", return_value=prior),
            patch.object(run, "observer", return_value=lambda **kwargs: dict(prior)),
        ):
            with self.assertRaisesRegex(ValueError, "different calibrated replay"):
                run.run()


if __name__ == "__main__":
    unittest.main()
