"""Regression checks for the autoregressive control table and reach argument."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from verify import inventory
import window_records as window


class TestWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = window.load()

    def test_render_and_inventory(self):
        window.verify()
        text = window.TEX.read_text()
        self.assertEqual(inventory(text), (1, len(window.NAMES)))
        self.assertIn("Linear & 6.7754 & 6.8481 & 0 & 404,951", text)
        self.assertIn(r"\(-0.1483\;[-0.2398,-0.0629]\)", text)
        self.assertIn(r"\(-0.0043\;[-0.0186,0.0105]\)", text)
        self.assertIn(r"11.75\%", text)
        self.assertIn(r"\texttt{query-timing.json}", text)
        self.assertEqual(len(window.SOURCES), 9 + 2 * (len(window.NAMES) - 5))

    def test_shared_lexical_arm(self):
        data = deepcopy(self.records)
        data["ar-control-35.json"]["runs"]["30"]["exact"] -= 1 / 512
        with self.assertRaises(ValueError):
            window.render(data)

    def test_control_answer_counts(self):
        data = deepcopy(self.records)
        data["ar-control-35.json"]["runs"]["35"]["exact"] = 1 / 512
        with self.assertRaises(ValueError):
            window.render(data)

    def test_profile_swapped(self):
        data = deepcopy(self.records)
        data["attention-34-35.json"]["window"]["measured_positions_per_second"] *= 2
        with self.assertRaises(ValueError):
            window.render(data)

    def test_contrast(self):
        data = deepcopy(self.records)
        data["ar-control-35.json"]["contrasts"]["35-34"]["long_nll"]["estimate"] *= -1
        with self.assertRaises(ValueError):
            window.render(data)

    def test_phase_swap_preserves_total(self):
        data = deepcopy(self.records)
        counts = data["attention-34-35.json"]["window"]["attention"]["phases"]
        counts["forward"]["calls"] += 1
        counts["backward_grad_enabled"]["calls"] -= 1
        with self.assertRaises(ValueError):
            window.render(data)

    def test_shift_and_gap(self):
        for field in ("max_previous_ids", "last_reachable_gap"):
            data = deepcopy(self.records)
            data["window-reach.json"][field] -= 1
            with self.assertRaises(ValueError):
                window.render(data)

    def test_probe_ceiling(self):
        data = deepcopy(self.records)
        data["window-reach.json"]["spans"]["524288"]["development_net_ceiling_per_language"] = 1
        with self.assertRaises(ValueError):
            window.render(data)

    def test_linear_panel(self):
        for metric in ("long_nll", "context_benefit", "profile_rate_ratio"):
            data = deepcopy(self.records)
            contrast = data["ar-control-36.json"]["contrasts"]["30-36"]
            if metric == "profile_rate_ratio":
                contrast[metric] = 1 / contrast[metric]
            else:
                contrast[metric]["estimate"] *= -1
            with self.assertRaises(ValueError):
                window.render(data)

    def test_query_checks_and_distinct_source_pins(self):
        for pins, key in (
            (window.QUERY_CODE, "query_timing/check.py"),
            (window.SOURCES, window.TIMING),
        ):
            with patch.dict(pins, {key: "0" * 64}), self.assertRaises(ValueError):
                window.load()
        timing = deepcopy(self.records[window.TIMING])
        timing["aligned_16k_query_spans"].reverse()
        with self.assertRaises(ValueError):
            window.check_timing(timing)
        for family in ("sparse", "hybrid"):
            for key in self.records[window.TIMING][family]:
                timing = deepcopy(self.records[window.TIMING])
                timing[family][key] = False
                with self.assertRaises(ValueError):
                    window.check_timing(timing)

    def _generated(self, slot):
        """In-memory test only. Exercise both request identities without loading later screens."""
        family, keep = {37: ("sparse", 10), 38: ("hybrid", 8)}[slot]
        arm = f"s{slot}-{family}-s42"

        def encode(x):
            return (json.dumps(x, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()

        report = deepcopy(self.records["s36-linear-s42.json"])
        cfg = report["recipe"]
        cfg["architecture"]["family"] = family
        cfg["policy"][0] = keep
        cfg["id"] = arm
        options = {k: v for k, v in cfg.items() if k not in ("stream", "teacher_sha256")}
        spec = dict(
            config=dict(options, steps=512), id=arm, kind="train", minutes=75, phase="screen"
        )
        report["receipt"].update(id=arm, spec=sha256(encode(spec)).hexdigest())
        checkpoint = sha256(("fixture-" + arm).encode()).hexdigest()
        report["checkpoint"] = checkpoint
        dev = report["intervals"][-1]["development"]
        for row in (dev, dev["linked"]):
            row.update(family=family, routing_available=True)
        exact = slot / 512
        dev["linked"]["overall"]["learned"]["exact"] = exact
        blob = encode(report)
        panel = deepcopy(self.records["ar-control-36.json"])
        panel["control"] = slot
        runs = panel["runs"]
        runs[str(slot)] = dict(
            runs.pop("36"),
            arm=arm,
            checkpoint=checkpoint,
            report=sha256(blob).hexdigest(),
            exact=exact,
        )
        panel["contrasts"] = {k.replace("36", str(slot)): v for k, v in panel["contrasts"].items()}
        for pair, row in panel["contrasts"].items():
            left, right = pair.split("-")
            row["exact"] = dict(estimate=runs[left]["exact"] - runs[right]["exact"], ci95=[-1, 1])
        return {arm + ".json": blob, f"ar-control-{slot}.json": encode(panel)}

    def test_routed_append(self):
        files = {}
        original = Path.read_bytes

        def read(path):
            return files[path.name] if path.name in files else original(path)

        with (
            patch.dict(window.NAMES),
            patch.dict(window.SOURCES),
            patch.object(Path, "read_bytes", read),
        ):
            for slot in (37, 38):
                window.NAMES.pop(str(slot), None)
                for name in self._generated(slot):
                    window.SOURCES.pop(name, None)
            for slot in (37, 38):
                trial = self._generated(slot)
                files.update(trial)
                report, panel = (sha256(x).hexdigest() for x in trial.values())
                window.append_control(slot, report_sha256=report, panel_sha256=panel)
                body = window.render(window.load())
                self.assertEqual(inventory(body), (1, 5 + len(files) // 2))
                self.assertIn(f" & {slot} & ", body)
                for name in trial:
                    with (
                        patch.dict(window.SOURCES, {name: "0" * 64}),
                        self.assertRaises(ValueError),
                    ):
                        window.load()
                with self.assertRaises(ValueError):
                    window.append_control(slot, report_sha256=report, panel_sha256=panel)
            with self.assertRaises(ValueError):
                window.append_control(39, report_sha256="1" * 64, panel_sha256="2" * 64)
