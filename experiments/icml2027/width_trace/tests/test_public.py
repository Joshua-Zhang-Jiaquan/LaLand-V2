"""Exercise unmodified allocation attestation on generated v4 records."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from width_checks.tests.test_width import Fixture, INVENTORY, pin
import width_trace as w
from width_trace.__main__ import table


def generate(stage, tail, arm="F1", mode="omit_last_per_group", held=False):
    with TemporaryDirectory() as tmp, patch.object(w.wc, "INVENTORY", INVENTORY):
        f = Fixture(Path(tmp).resolve(), stage=stage, tail=tail, arm=arm, held=held)
        count = 211 if stage == 2 else 256
        f.rows[f.step]["answer_count"] = count
        phases = w.trace(arm, f.n, count, outer=mode)
        total = sum(phases.values())
        replay = total - phases["forward"] - phases["backward"]
        for k, v in (
            ("forward", phases["forward"]),
            ("backward", phases["backward"]),
            ("backward_grad_enabled", replay),
        ):
            f.trace["operators"][k]["aten.mm"]["matrix_flops"] = v
            f.trace["phases"][k]["matrix_flops"] = v
        for rank in f.trace["workers"]:
            rank["matrix_flops"] = total // 8
        f.trace["total"]["matrix_flops"] = total
        unit = total / (16 * f.n)
        rate = unit * f.profile["training_throughput"] / 1e12
        f.cost.update(
            matrix_flops_per_position=unit,
            unmasked_matrix_flops_per_position=unit,
            estimated_global_matrix_tflops=rate,
            estimated_per_gpu_matrix_tflops=rate / 8,
        )
        if tail:
            f.ticket["profiles"][f.rid] = pin(
                dict(f.profile, cost=f.cost, id=f.rid, policy=None, stream=[4096, 16])
            )
        item = f.attest()
        sidecars = dict(
            profile=sha256(json.dumps(f.profile, sort_keys=True, indent=2).encode()).hexdigest(),
            replay=pin(f.replay),
        )
        rows = [v for i, v in f.rows.items() if i > f.start]
        receipt = dict(
            sidecars=sidecars,
            interval=w.boundary.stats(rows, f.start, f.stop),
            previous=f.start,
            positions=f.after["tokens"],
            reported_gate=(not held if tail else None),
        )
        return item, receipt


class Verification(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = [generate(i, end) for i in (2, 3, 4) for end in (False, True)]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "evidence").mkdir()
        self.pins = dict(answers={}, artifacts={})
        self.records = {}
        for p in (
            patch.object(w, "HERE", self.folder),
            patch.object(w.chain, "report", return_value=self.records),
        ):
            p.start()
            self.addCleanup(p.stop)

    def output(self):
        (self.folder / "pins.json").write_text(json.dumps(self.pins))
        return w.report()

    def save(self, item, receipt):
        name = f"{item['arm']}-{item['stop']}.json"
        raw = json.dumps(item, sort_keys=True, indent=2).encode() + b"\n"
        (self.folder / "evidence" / name).write_bytes(raw)
        self.pins["artifacts"][name] = sha256(raw).hexdigest()
        sample = item["trace"]["sample_step"]
        self.pins["answers"][str(sample)] = 211 if sample == 10884 else 256
        self.records[item["arm"], item["stop"]] = receipt

    def test_all_stops(self):
        self.assertEqual(w.NAMES["F2-11394.json"], (11394, "F2"))
        for args in reversed(self.inputs):
            self.save(*args)
        items, work = self.output()
        self.assertEqual(len(items), 6)
        self.assertEqual(list(work), [(10884, "F1"), (11396, "F1"), (11652, "F1")])
        for row in work.values():
            self.assertEqual(row["observed"], row["expected"])
        text = table(items, work)
        self.assertEqual(text.count("Skip last"), 3)
        self.assertIn("F1-11002.json", text)
        self.assertIn("F1-11778.json", text)
        self.assertEqual(text, table(dict(reversed(list(items.items()))), work))
        self.assertNotIn("attempt", text)

    def test_stage_end_without_profile_file(self):
        item, receipt = generate(2, True, arm="H2", held=True)
        self.save(item, receipt)
        with self.assertRaisesRegex(ValueError, "missing public"):
            self.output()
        self.records["H2", 11002] = generate(2, False, arm="H2")[1]
        text = table(*self.output())
        self.assertIn("Held", text)
        self.assertIn("| 0.0000 |", text)

    def test_other_scenarios(self):
        for mode in ("bypass_outer", "full_outer"):
            item, receipt = generate(2, False, mode=mode)
            self.save(item, receipt)
            r = self.output()[1][10884, "F1"]
            self.assertEqual(r["scenario"], mode)
            self.assertNotEqual(r["expected"], r["observed"])

    def test_pins(self):
        self.assertIn("No allocation", table(*self.output()))
        self.save(*self.inputs[0])
        for section, key, v in (
            ("answers", "10884", 212),
            ("answers", "11652", 256),
            ("artifacts", "F1-11002.json", "0" * 64),
            ("artifacts", "F3-11002.json", "3" * 64),
        ):
            with (
                self.subTest(key=key),
                patch.dict(self.pins[section], {key: v}),
                self.assertRaises(ValueError),
            ):
                self.output()
        self.pins["artifacts"].clear()
        with self.assertRaises(ValueError):
            self.output()

    def test_mutations_even_with_refreshed_digests(self):
        for part, key, value in (
            ("trace", "workers", 7),
            ("trace", "sample_step", 10885),
            ("trace", "mass_coordinates", 0),
            ("trace", "estimated_per_gpu_matrix_tflops", 0),
            ("restart", "discarded_positions", 0),
            ("restart", "rank_updates", 8),
            ("restart", "exact_rank_updates", 15),
            ("restart", "scalar_bound_sufficient", False),
            ("profile", "training_throughput", 1),
            ("clock", "events", 125),
            ("clock", "other_trainer_h100h", 0),
            ("allocation", "peak_board_gib", 50),
        ):
            item, receipt = deepcopy(self.inputs[0])
            item[part][key] = value
            self.save(item, receipt)
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.output()

    def test_duplicate_trace_and_charge(self):
        self.save(*self.inputs[0])
        for section, k, v in (
            ("clock", "instrumented_h100h", 5 / 450),
            ("trace", "execution_sha256", "2" * 64),
        ):
            item, receipt = deepcopy(self.inputs[1])
            item[section][k] = v
            self.save(item, receipt)
            with self.assertRaises(ValueError):
                self.output()

    def test_preserve_small_relative_alarm(self):
        item, receipt = deepcopy(self.inputs[0])
        r = item["restart"]
        r.update(
            exact_rank_updates=15, max_fraction_of_logged_scalar_tolerance=0.02, drift_alarm=True
        )
        r["max_abs_scalar"]["denoise"] = 0.00012
        item["drift_alarm"] = True
        self.save(item, receipt)
        self.assertIn("| Yes | Yes |", table(*self.output()))
