"""Fabricated rank-level observations. No devices or private reports."""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from generated_device.tests.test_verify_result import pin, EQUAL
from sustained_protocol.tests.test_report import fake
from stable_device import checks, entry, settings, allocation


def policy():
    return dict(design=entry.DESIGN, policy="strict-d2-v1", workspace=":4096:8",
                deterministic=True, warn_only=False, fill=True, cudnn_deterministic=True,
                cudnn_benchmark=False, tf32=False, convolution_tf32=True,
                bf16_reduction=True, gemm="highest", cuda="12.8", cudnn=92000,
                nccl=[2, 26, 2], sdpa=dict(math=True, efficient=True, flash=True, cudnn=True))


def isolated():
    same = dict(hash_equal=True, max_abs=0., max_fraction=0.)
    channels = {k: deepcopy(same) for k in checks.CHANNEL}
    cases = {}
    for name in checks.STUDIES:
        modes = checks.POLICIES if name in checks.ATTN else checks.POLICIES[:2]
        cells = cases[name] = {}
        for mode in modes:
            cell = dict(status="ok", backends=["decomposed" if name in checks.ATTN else "page_read"],
                        **deepcopy(channels))
            if mode != "default":
                cell["vs_default"] = deepcopy(channels)
            cells[mode] = cell
    vjp = dict(version="isolated-vjp-v1", device="cuda", tiny=False, seed=42, repeats=3,
               cases=cases, complete=True)
    return dict(vjp=vjp, scans={k: deepcopy(channels) for k in checks.SCAN})


def example():
    speed, ref = fake()
    witnesses = []
    for rank in range(8):
        x = {}
        for pair in checks.PAIRS:
            after = ref["updates"][pair.split("_vs_")[0]]
            d = x[pair] = {}
            for key in (checks.KEYS if rank == 0 else ("local",)):
                v = after["local"][rank] if key == "local" else after["state"][key]
                d[key] = dict(category=key, tensors=v["tensors"], elements=v["elements"],
                              different_tensors=0, failed_tensors=0, different_elements=0,
                              violations=0, first_failure=None, worst_failure=None,
                              error_l2=0., relative_l2=0., reference_l2=1., current_l2=1., **EQUAL)
        witnesses.append(x)
    ref["stability"] = dict(settings=policy(), preflight=[isolated() for _ in range(8)],
                             witnesses=witnesses)
    speed["stability"] = policy()
    return speed, ref


class Audit(unittest.TestCase):
    def test_valid_and_required_modes(self):
        speed, ref = example()
        self.assertTrue(checks.validate(ref)["passed"])
        self.assertTrue(checks.validate_timing(speed, ref)["usable_for_feasibility"])
        speed["stability"]["nccl"][1] += 1
        with self.assertRaises(ValueError):
            checks.validate_timing(speed, ref)
        old = isolated()
        cell = old["vjp"]["cases"]["attention_initial"]
        loss = dict(hash_equal=False, max_abs=0.01, max_fraction=1.2)
        cell["default"]["backward"] = loss.copy()
        checks.prelude(old)
        cell["deterministic"]["backward"] = loss.copy()
        with self.assertRaises(ValueError):
            checks.prelude(old)

    def test_negative_evidence_and_attribution(self):
        _, ref = example()
        change = dict(passed=False, exact=False, max_abs=0.25, max_fraction=25.)
        key = "c1_vs_n1"
        ref["updates"]["c1"]["local"][3]["sha256"] = pin("not equal")
        ref["comparisons"][key].update(change, tensors=change.copy())
        ref.update(exact=False, passed=False)
        row = ref["stability"]["witnesses"][3][key]["local"]
        tag = dict(kind="gradient", tensor_id=pin("opaque"))
        row.update(change, different_elements=1, different_tensors=1, failed_tensors=1,
                   violations=1, first_failure=tag, worst_failure=tag, error_l2=.25,
                   relative_l2=.25)
        self.assertFalse(checks.validate(ref)["passed"])
        for field, bad in (("max_fraction", 26.), ("category", "moments"),
                           ("error_l2", 0.), ("first_failure", None), ("tensors", False),
                           ("worst_failure", dict(tag, tensor_id="raw label")), ("violations", 0)):
            with self.subTest(field=field), patch.dict(row, {field: bad}):
                with self.assertRaises(ValueError):
                    checks.validate(ref)

    def test_missing_inventory_and_invalid_norms(self):
        _, ref = example()
        evidence = ref["stability"]
        for key, val in (("preflight", evidence["preflight"][1:]),
                         ("witnesses", evidence["witnesses"][:-1])):
            with patch.dict(evidence, {key: val}), self.assertRaises(ValueError):
                checks.validate(ref)
        row = evidence["witnesses"][0]["cr_vs_c2"]["clipped"]
        for key, val in (("reference_l2", float("nan")), ("violations", True),
                         ("relative_l2", -0.1), ("max_fraction", 0.1), ("unknown", 1)):
            with patch.dict(row, {key: val}), self.assertRaises(ValueError):
                checks.validate(ref)

    def test_settings_and_launcher(self):
        for key, val in (("fill", False), ("warn_only", True), ("tf32", True),
                         ("deterministic", 1), ("gemm", "high"), ("workspace", ":16:8")):
            with self.assertRaises(ValueError):
                settings.validate(dict(policy(), **{key: val}))
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": "bad",
                                     "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}):
            env = entry.environment(Path("."))
            self.assertEqual(env["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertNotIn("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", env)
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], "bad")
        self.assertEqual(sha256((Path(__file__).parents[1] / "DESIGN.md").read_bytes()).hexdigest(),
                         entry.DESIGN)
        self.assertEqual(entry.spec()["minutes"], 30)
        self.assertEqual(entry.spec(True)["minutes"], 120)

    def test_preserve_all_charges_and_no_extra_attempt(self):
        from generated_device.tests.test_allocation import PostTraining
        t = PostTraining()
        t.setUp()
        old = allocation.numerical.SLOT
        row = dict(id="failed-science", hours=.88222, status="job_succeeded")
        t.rows[old] = row
        args = dict(t.params, prior=row["id"])
        self.assertEqual(allocation.scope(t.raw, **args)["with_proposal"], 40)
        for change in ({"status": "job_failed"}, {"id": "other"}, {"hours": .882}):
            with patch.dict(row, change), self.assertRaises(ValueError):
                allocation.scope(t.raw, **args)
        t.rows[allocation.SLOT] = dict(row, id="recheck")
        with self.assertRaises(ValueError):
            allocation.scope(t.raw, **args)
        self.assertEqual(allocation.scope(t.raw, **args, recheck="recheck")["total"], 32)
        t.rows[allocation.SPEED] = dict(row, status="job_running", id="speed")
        live = dict(t.raw, committed=48, research_committed=40, research_running=40)
        self.assertEqual(allocation.scope(live, **args, recheck="recheck",
                                          diagnostic="speed")["original"], 8)
        t.rows[entry.TIMED + "/002"] = dict(row, id="extra")
        with self.assertRaises(ValueError):
            allocation.scope(live, **args, recheck="recheck", diagnostic="speed")
