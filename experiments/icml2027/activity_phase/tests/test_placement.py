"""No external data. Verify native striding, trusted receipts and within-update contrasts."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from activity_phase import placement as p


def write(path, obj):
    body = json.dumps(obj).encode()
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def synthetic(root):
    folder = root / p.PART
    folder.mkdir()
    rows = [{"task": "sparse", "answers": [[50, 54], [95, 97]]}
            if i in (0, 1, 10, 11) else {"task": "plain", "answers": []}
            for i in range(16)]
    digest = write(folder / "rows.json", rows * 128)
    release = write(folder / "release.json", dict(count=2048, width=65536, rows=digest))
    workers = [dict(rank=i, matrix_flops=(80 if i < 4 else 100)) for i in range(8)]
    trace = dict(step=8836, width=65536, world=8, batch=16, positions=65536 * 16,
                 replay_seconds=12, workers=workers, total=dict(matrix_flops=720))
    for role in p.ROLES:
        key = "iterative-v4-" + role.lower() + "-s42"
        out = root / "results" / key
        out.mkdir(parents=True)
        execution = write(out / "execution-65536.json", trace)
        pin = dict(step=8954, world=8, seed=42, data={p.PART: release},
                   recipe=dict(id=key, seed=42, arm=role, cycle=4),
                   replays={"1": dict(step=8836, execution_sha256=execution)})
        write(out / "step-008954.json", pin)
    return out


def panel():
    """Rotate an imbalanced set with additive board and common-time offsets."""
    base = ["LL", "LP", "PL"] + ["PP"] * 5
    tags = [base[i:] + base[:i] for i in range(8)]
    panels = [[[80 + r - 20 * (t[k] == "L") + i for r, t in enumerate(row)]
               for k in range(2)] for i, row in enumerate(tags)]
    return tags, panels


class TestPlacement(unittest.TestCase):
    def test_native_stride_and_lower_bound(self):
        self.assertEqual(p.layouts(), {4: 1120, 5: 672, 6: 28})
        self.assertEqual(p.pairs([3, 5] + [0] * 6 + [7, 9] + [0] * 6),
                         [(3, 7), (5, 9)] + [(0, 0)] * 6)
        with self.assertRaises(ValueError):
            p.pairs([0] * 16)

    def test_registration_and_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic(root)
            schedule, arms = p.registered(root, root)
            self.assertEqual(schedule[8836], [(6, 0)] * 2 + [(0, 6)] * 2 + [(0, 0)] * 4)
            ex = arms["F1"][2]
            report = p.trace_summary(ex, schedule[8836], {"seconds": 12})
            self.assertTrue(report["mixed_below_plain_with_equal_cost_by_count"])
            self.assertEqual(report["groups"]["LP"]["answer_positions"], [6, 6])
            self.assertAlmostEqual(report["max_over_mean_matrix_flops"], 10 / 9)
            ex["workers"].reverse()
            with self.assertRaisesRegex(ValueError, "unordered"):
                p.trace_summary(ex, schedule[8836], {"seconds": 12})

    def test_each_receipt_matters(self):
        for target in ("release.json", "rows.json", "execution-65536.json", "step-008954.json"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out = synthetic(root)
                path = (out if target.startswith(("step", "execution")) else root / p.PART) / target
                if target.startswith("step"):
                    pin = json.loads(path.read_bytes())
                    pin["data"][p.PART] = "wrong"
                    write(path, pin)
                else:
                    path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaises(ValueError):
                    p.registered(root, root)

    def test_bad_answers(self):
        for spans in (((4, 6), (5, 7)), ((0, 65537),), ((10, 10),), ()):
            with self.assertRaises(ValueError):
                p.lengths(json.dumps([dict(task="sparse", answers=spans)]).encode())

    def test_board_and_time_offsets(self):
        tags, obs = panel()
        metrics = p.association(tags, obs)
        self.assertAlmostEqual(metrics["per_linked_row"], -10)
        self.assertAlmostEqual(metrics["update_r2"], 1)
        self.assertAlmostEqual(metrics["snapshot_r2"], 2 / 3)
        self.assertEqual(metrics["mappings_at_least_as_negative"], 1)
        swapped = [[v[1:] + v[:1] for v in pair] for pair in obs]
        self.assertGreater(p.association(tags, swapped)["mappings_at_least_as_negative"], 1)

    def test_order_crossover(self):
        tags, obs = panel()
        samples = [(p.audit.Window(0, 10, 0),
                    [[(t, (v - r, 0)) for r, v in enumerate(row)]
                     for t, row in zip((2, 7), pair)]) for pair in obs]
        result = p.measure(tags, samples, 0)
        self.assertEqual(result["paired"]["LP_vs_PL"]["mean"], 0)
        self.assertEqual([x["mean"] for x in result["LP_vs_PL_by_elapsed_half"]], [-20, 20])
        self.assertEqual(result["paired"]["LL_vs_PP"]["mean"], -20)
        self.assertEqual(result["paired"]["one_vs_PP"]["mean"], -10)
