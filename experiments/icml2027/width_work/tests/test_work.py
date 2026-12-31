"""Archived aggregate and small integer tests. Never instantiate a reader."""

import json
import unittest
from pathlib import Path

from stream_limits.audit import load as reference
from width_work import ROLES, STAGES, diagnose, rates, trace
from width_work.__main__ import exposure, report
from width_work.evidence import calibrated, load, tiny_joint, tiny_outer


class Work(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = report()

    def test_reproduce(self):
        path = Path(__file__).resolve().parents[1] / "counts.json"
        self.assertEqual(path.read_text(), json.dumps(self.study, sort_keys=True, indent=2) + "\n")

    def test_quoted_matrix_table(self):
        prose = (Path(__file__).resolve().parents[1] / "README.md").read_text()
        for row in self.study["widths"].values():
            values = row["scheduled_matrix"]
            per_million = row["scheduled"]["positions"] * 1000000
            expected = " / ".join(f"{values[k]['nested']/per_million:.2f}" for k in ROLES)
            self.assertIn(expected, prose)
        for arm in ROLES:
            r = rates(arm)
            self.assertIn(
                f"| {arm} | {r.prefill:,} | {r.body:,} | {r.derivative:,} | {r.inner:,} |", prose
            )

    def test_reader_delta(self):
        for family in ("F", "H"):
            first = rates(family + "1")
            second = rates(family + "2")
            self.assertEqual(first.prefill, second.prefill)
            self.assertEqual(first.inner, second.inner)
            self.assertEqual(second.body - first.body, 181696)
            self.assertEqual(second.derivative - first.derivative, 2 * first.read)
        self.assertEqual(rates("H1").prefill - rates("F1").prefill, 20 * 10112000)
        self.assertEqual(rates("H1").body - rates("F1").body, -20 * 89600)

    def test_corrupted_observations(self):
        observed = reference("stream_accounting/cycle-four.json")["arms"]["H2"]["samples"]
        phases = observed["65536"]["phases"]
        key = "matrix_flops_per_position"
        phases["backward_grad_enabled"][key] += 1
        phases["backward"][key] -= 1
        with self.assertRaisesRegex(ValueError, "phase"):
            calibrated("H2", observed)
        cpu = load("stream_outer/work.json")
        cpu["runs"][-1]["steps"][-1]["control"]["backward"]["matrix"] += 1
        with self.assertRaisesRegex(ValueError, "tiny matrix"):
            tiny_outer(cpu)
        joint = load("stream_joint/calls.json")
        joint["results"]["H1"]["both"]["joint"]["backward"]["nonzero"] = 1
        with self.assertRaisesRegex(ValueError, "dispatch"):
            tiny_joint(joint)

    def test_stage_composition(self):
        raw = load("continuity/exposure.json")["scheduled_including_prefix"]["131072"]
        stage = STAGES[2]
        self.assertEqual(exposure(stage, raw)["answers"], 128437)
        for key in ("synthetic_rows", "last_step", "total_ce_tokens"):
            with self.assertRaises(ValueError):
                exposure(stage, {**raw, key: raw[key] + 1})
        # Stress both the minimum and maximum possible number of spill tiles.
        math_rows = raw["synthetic_rows_by_task"]["math"]
        for n in (16, 352, 353):
            labels = (raw["synthetic_rows"] - math_rows) * 64 + math_rows * n
            copy = dict(
                raw,
                synthetic_answer_ce_tokens=labels,
                total_ce_tokens=raw["plain_ce_tokens"] + labels,
            )
            if n == 353:
                with self.assertRaises(ValueError):
                    exposure(stage, copy)
            else:
                tiles = (
                    raw["plain_ce_tokens"] // 256
                    + raw["synthetic_rows"]
                    + (math_rows if n > 256 else 0)
                )
                self.assertEqual(exposure(stage, copy)["active_forward_tiles"], [tiles, tiles])

    def test_trace_and_schedule(self):
        for arm in ROLES:
            for n, row in self.study["widths"].items():
                width = int(n)
                s = row["scheduled"]
                m = row["scheduled_matrix"][arm]
                # No distribution assumptions about the labels in individual updates.
                count, rem = divmod(s["answers"], s["steps"])
                for mode, key in [
                    ("omit_last_per_group", "nested"),
                    ("full_outer", "full_outer_scenario"),
                    ("bypass_outer", "direct_cast"),
                ]:
                    total = sum(
                        sum(trace(arm, width, count + i, outer=mode).values()) * k
                        for i, k in enumerate((s["steps"] - rem, rem))
                    )
                    self.assertEqual(total, m[key])
                self.assertEqual(m["nested"] - m["joint_both"], m["direct_cast"] - m["direct_both"])
        for args in (
            ("F1", 131072.0, 256),
            ("HF", 65536, 256),
            ("F1", 131072, True),
            ("F1", 65536, 0),
        ):
            with self.assertRaises(ValueError):
                trace(*args)
        with self.assertRaises(ValueError):
            trace("H2", 262144, 256, outer="automatic")

    def test_second_update(self):
        for mode in ("omit_last_per_group", "full_outer", "bypass_outer"):
            for n, count, step in (
                (131072, 241, 10884),
                (262144, 256, 11396),
                (524288, 256, 11652),
            ):
                total = sum(trace("F2", n, count, outer=mode).values())
                self.assertEqual(
                    diagnose("F2", n, total), dict(step=step, scenario=mode, implied_answers=count)
                )
                with self.assertRaises(ValueError):
                    diagnose("F2", n, total + 1)
        with self.assertRaises(ValueError):
            diagnose("H1", 262144, sum(trace("H1", 262144, 255).values()))

    def test_archive_and_calls(self):
        for row in self.study["widths"].values():
            # Simulate the actual equal-width append stack and logical reads.
            merges = []
            chunk = []
            stack = []
            c = row["cuts"]
            for _ in range(c):
                copied = 0
                size = 1
                while stack and stack[-1] <= size:
                    size += stack.pop()
                    copied += size
                stack.append(size)
                merges.append(copied * 4096 * (512 + 4))
                chunk.append(len(stack))
            for case in ("nested", "direct"):
                indexes = list(range(c)) * 2
                if case == "nested" and c > 16:
                    indexes += [i for i in range(c) if i % 16 != 15]
                r = row["per_row"][case]
                self.assertEqual(r["kv_and_id_merge_bytes"], sum(merges[i] for i in indexes))
                self.assertEqual(
                    r["kv_and_id_gather_bytes"],
                    sum(chunk[i] for i in indexes) * 128 * 16 * (3 * 512 + 65 * 4),
                )
            for family, layers in (("F", 28), ("H", 8)):
                options = row["two_plain_rank"][family]
                native = options["native"]
                joint = options["joint_native"]
                self.assertEqual(native["score_fills"], 2 * joint["score_fills"])
                self.assertEqual(native["gradient_fills"], 2 * joint["gradient_fills"])
                self.assertEqual(native["nonzero"], joint["layouts"])
                self.assertEqual(native["score_fills"], (native["segment"] + 2 * c) * 2 * layers)
                self.assertEqual(native["ce"], (native["segment"] + 2 * c) * 16)
                self.assertEqual(options["joint_both"]["table_casts"], 2)
                self.assertEqual("outer_both" in options, c > 16)
