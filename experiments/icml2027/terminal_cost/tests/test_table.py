"""Synthetic four-reader stage grids with no real receipts, checkpoints or logs."""

from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from terminal_cost import run, table
from terminal_cost.run import b, history, ordinary
from terminal_effect import GRIDS
from wide_effect import _contrasts
from window_gain import ARMS, STRATA, digest


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, sort_keys=True) + "\n")
    return b.file_hash(path)


def public_rows(now, prior):
    # Every parent within a stratum has the same scores, so its paired interval is exact.
    def effects(zone):
        def values(cohort):
            return {
                a: np.array([[r[k][zone] for k in ("short", "long")] for r in t[2]["rows"][::64]])
                for a, t in cohort.items()
            }

        return {
            k: dict(
                mean=float(x.mean()),
                ci95=[float(x.mean())] * 2,
                by_domain=dict(zip(STRATA, x.tolist(), strict=True)),
            )
            for k, x in _contrasts(values(now), values(prior)).items()
        }

    return dict(
        arms=list(ARMS),
        draws=10000,
        seed=42,
        split="development",
        scoring_width=16384,
        short_width=4096,
        cases=ordinary.CASES,
        documents=256,
        suffix=256,
        targets=dict(all=65536, first=2048, later=63488),
        progression_checked=18,
        effects={k: effects(k) for k in ("all", "first", "later")},
    )


def fixtures(root, stack):
    for obj, name, path in (
        (b, "HERE", root / "boundaries"),
        (ordinary, "HERE", root / "ordinary"),
        (history, "BASE", root),
        (history, "FIRST", save(root / "efficiency_v4/through-8834.json", {})),
        (history, "STOPPED", save(root / "restart_audit/stopped.json", {})),
    ):
        stack.enter_context(patch.object(obj, name, path))
    bounds, receipts, moments, groups, pins, endpoints = {}, {}, {}, {}, {}, {}
    for i, n in enumerate(sorted({n for grid in GRIDS.values() for n in grid} | set(b.STOPS))):
        receipts[n], moments[n] = {}, {}
        for j, a in enumerate(ARMS):
            moments[n][a] = dict(
                credited_hours=float(20 + 10 * i + (0, 5, 30, 0)[j]),
                trainer_hours=float(100 + 10 * i + (13, 0, 10, 10)[j]),
                prefix_sha256=digest(["prefix", n, a]),
            )
            base = 5.0 if n == 11770 and a == "F2" else (4.0, 3.75, 5.0, 5.0)[j]
            rows = []
            for d in range(4):
                row = {}
                for key, delta in (("long", 0.0), ("short", 0.125 * j)):
                    v = base + delta + d / 4 - i / 64
                    row[key] = dict(nll=v, all=v, first=v + 0.5, later=v - 0.5 / 31)
                rows.extend([row] * 64)
            obs = dict(
                arm=a,
                step=n,
                size=42,
                positions=b.positions(n),
                sha256=digest([a, n]),
                nll=base + 0.375 - i / 64,
                sidecar=digest(["side", n, a]),
                dev=digest(["dev", n, a]),
            )
            if n in b.STOPS:
                bounds[a, n] = dict(
                    checkpoint=obs["sha256"],
                    bytes=42,
                    sidecars=dict(current=obs["sidecar"], development=obs["dev"]),
                    development_nll=obs["nll"],
                    cumulative_optimizer_gpu_hours=moments[n][a]["credited_hours"],
                    cumulative_trainer_gpu_hours=moments[n][a]["trainer_hours"],
                )
                obs["boundary"] = save(b.HERE / "evidence" / f"{a}-{n}.json", bounds[a, n])
            receipts[n][a] = obs, None, dict(rows=rows)
        groups[n] = dict(
            step=n,
            positions=b.positions(n),
            corpus=digest("corpus"),
            observations=[t[0] for t in receipts[n].values()],
        )

    stack.enter_context(patch.object(ordinary, "verified_boundaries", return_value=bounds))
    for end, grid in GRIDS.items():
        evidence = {}
        for n in grid[1:]:
            anchor = ordinary.ANCHORS[n]
            stats = public_rows(receipts[n], receipts[anchor])
            row = dict(
                version="wide-ordinary-v1",
                results=stats,
                code=digest("test"),
                current=groups[n],
                anchor=groups[anchor],
                training_width=b.STOPS[end][1].width,
            )
            name = f"all-{n}.json"
            pins[name] = evidence[name] = save(ordinary.HERE / "evidence" / name, row)
        points = {n: receipts[n] for n in grid}
        times = {n: moments[n] for n in grid}
        with (
            patch.object(run, "load_points", return_value=(points, evidence, stats["effects"])),
            patch.object(run, "read_clocks", return_value=times),
        ):
            endpoints[f"step-{end}.json"] = run.run(root, end)
    save(ordinary.HERE / "pins.json", pins)
    return endpoints


class TerminalTable(TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(TemporaryDirectory(dir=run.HERE)))
        cls.archive = fixtures(cls.root, stack)

    def setUp(self):
        temp = TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.pins = {k: save(self.path / k, x) for k, x in self.archive.items()}

    def test_checked_render(self):
        self.assertEqual(
            list(table.report(dict(reversed(self.pins.items())), self.path)), list(GRIDS)
        )
        text = table.render(self.pins, self.path)
        for phrase in (
            "10,000,000,000",
            "Target (point / lower)",
            "First interval",
            "Observed signs differ",
            "Unavailable before first observation",
            "Same positions",
            "Trainer estimated",
            "Optimizer earlier",
            "Optimizer later",
            "Trainer exact",
            "16K minus 4K",
            "0.5%",
        ):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("Same positions"), 6)
        self.assertTrue(text.endswith("\n"))
        for name in ("step-11778.json", "step-11650.json"):
            (self.path / name).unlink()
            self.pins.pop(name)
            self.assertEqual(len(table.report(self.pins, self.path)), len(self.pins))

    def test_inventory_and_pins(self):
        key = "step-11650.json"
        for pins in ({}, dict(self.pins, **{key: "a" * 64}), {key: self.pins[key]}):
            with self.assertRaises(ValueError):
                table.report(pins, self.path)
        (self.path / key).unlink()
        self.pins.pop(key)
        with self.assertRaises(ValueError):
            table.report(self.pins, self.path)

    def test_changed_public_input(self):
        path = ordinary.HERE / "evidence/all-11008.json"
        saved = path.read_bytes()
        self.addCleanup(path.write_bytes, saved)
        path.write_bytes(saved + b" ")
        with self.assertRaises(ValueError):
            table.report(self.pins, self.path)

    def test_fresh_pins_do_not_allow_false_receipts(self):
        key = "step-11778.json"
        for change in (
            lambda x, f, c: x.update(primary=1),
            lambda x, f, c: x.update(code=digest("wrong")),
            lambda x, f, c: x["boundaries"]["F2"].pop("10882"),
            lambda x, f, c: x.update(extra=0),
            lambda x, f, c: x["inputs"].pop("all-11770.json"),
            lambda x, f, c: x["costs"]["11650"]["F1"].update(prefix_sha256=digest("other")),
            lambda x, f, c: x["costs"]["11770"]["F1"].update(credited_hours=1.0),
            lambda x, f, c: f.update(caution=False),
            lambda x, f, c: f.update(budget=True),
            lambda x, f, c: f["brackets"]["F2"].update(later_weight=0.9),
            lambda x, f, c: f["effects"].pop("before"),
            lambda x, f, c: f["effects"]["same"]["long"].update(ci95=[0.0, 1.0]),
            lambda x, f, c: c["relative"].update(target=0.0),
            lambda x, f, c: c["relative"].update(lower_above_target=0),
            lambda x, f, c: c["first_short"].update(mean=False),
            lambda x, f, c: c["relative"]["by_domain"].update(qa=0.0),
            lambda x, f, c: c["short"].update(ci95=[1.0, 0.0]),
            lambda x, f, c: c["two_long"].update(ci95=[float("nan"), 4.0]),
            lambda x, f, c: c["one_long"].update(ci95=[0.0, 0.0]),
            lambda x, f, c: c["context"]["by_domain"].pop("math"),
            lambda x, f, c: x["results"]["H"]["credited_hours"]["effects"].update(before=c),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                obj = deepcopy(self.archive[key])
                pair = obj["results"]["F"]["credited_hours"]
                change(obj, pair, pair["effects"]["interpolated"])
                self.pins[key] = save(self.path / key, obj)
                with self.assertRaises(ValueError):
                    table.render(self.pins, self.path)

    def test_duplicate_fields_and_symlinks(self):
        key = "step-11394.json"
        path = self.path / key
        original = path.read_bytes()
        path.write_bytes(b'{"step":11394,' + original[1:])
        self.pins[key] = b.file_hash(path)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            table.report(self.pins, self.path)
        path.write_bytes(original)
        self.pins[key] = b.file_hash(path)
        target = path.with_suffix(".original")
        path.rename(target)
        path.symlink_to(target)
        with self.assertRaises(ValueError):
            table.report(self.pins, self.path)

    def test_target_and_zero_use_distinct_boundaries(self):
        # This direct rendering check uses a generated cell with a degenerate band.
        cells = deepcopy(
            self.archive["step-11778.json"]["results"]["H"]["trainer_hours"]["effects"]["same"]
        )
        self.assertIn("| no / no | no / no |", table._effect("H", "zero", cells))
        cells["relative"].update(
            mean=0.005,
            ci95=[0.005, 0.005],
            positive_estimate=True,
            positive_lower=True,
            estimate_at_target=True,
            lower_above_target=False,
        )
        self.assertIn("| yes / yes | yes / no |", table._effect("H", "target", cells))
