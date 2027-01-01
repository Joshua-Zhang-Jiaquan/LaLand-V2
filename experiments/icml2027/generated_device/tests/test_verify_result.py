"""Invented report fields and digest identities for the independent offline checks."""

from copy import deepcopy
from hashlib import sha256
import json
import math
import re
from unittest import TestCase

from generated_device.telemetry import summarize
from generated_device.verify_result import validate

DATA = [
    "47725158446f985f2481a2ca91d0c854615da2d0a557fbe9d62495db1287a035",
    "4338cad279f277835c089fc6f9f768ee08ea51d4bb999e7952a47132b9c27484",
]
LR = [9.373964153953678e-05, 9.366386008777139e-05]
EQUAL = dict(passed=True, exact=True, max_abs=0.0, max_fraction=0.0)
GB = 10**9


def pin(name):
    return sha256(f"test only {name}".encode()).hexdigest()


def inventory(name, tensors=237, elements=200527043):
    return dict(sha256=pin(name), tensors=tensors, elements=elements)


def state(count):
    d = dict(
        count=count,
        groups=pin(f"groups{count}"),
        trainable=237,
        weights=inventory(f"weights{count}", 241, 200795843),
        moments=None,
    )
    if count:
        d.update(
            moments=inventory(f"moments{count}", 711, 401054323),
            preclip=inventory(f"before{count}"),
            clipped=inventory(f"after{count}"),
        )
    return d


def record(count):
    step = 10882 + count
    inputs = [
        [
            dict(index=i, seed=42 + step * 64 + i, sync=i >= 8, inputs=pin(f"input{step}/{i}"))
            for i in (r, r + 8)
        ]
        for r in range(8)
    ]
    return dict(
        identity=dict(
            step=step,
            count=count,
            data=DATA[count - 1],
            groups=pin(f"groups{count}"),
            inputs=inputs,
        ),
        metrics=dict(
            denoise=10.0,
            answers=8.0,
            router=0.0,
            state_loss=2.0,
            grad=5.0,
            background=0.5,
            objective=9.92,
            width=131072,
            batch=16,
            packed=None,
            answer_count=256,
            lr=LR[count - 1],
        ),
        local=[inventory(f"local{step}/{r}") for r in range(8)],
        state=state(count),
    )


def fixture():
    names = ("n1", "n2", "nr", "c1", "c2", "cr")
    counts = [1, 2, 2, 1, 2, 2]
    workers = []
    for i in range(8):
        start = 10**18 + i * 10**6
        workers.append(dict(start_ns=start, end_ns=start + 20 * GB, duration_ns=20 * GB))
    events = []
    for name in names:
        rows = [
            dict(
                rank=i,
                seconds=1.0 + i / 8,
                allocated=12 * GB,
                active=14 * GB,
                reserved=19 * GB,
                current=12 * GB,
                used=20 * GB,
                total=80 << 30,
                free=(80 << 30) - 20 * GB,
                busy=0.5,
            )
            for i in range(8)
        ]
        events.append(dict(name=name, rows=rows, peaks=summarize(rows, 1.875)))
    return dict(
        version="generated-device-v1",
        synthetic=True,
        approved=False,
        credit_hours=0,
        backend="nccl",
        world=8,
        width=131072,
        arm="D2",
        seed=42,
        teacher_seed=42,
        teacher_source="fresh",
        optimizer_counts=counts,
        steps=[10883, 10884, 10884] * 2,
        torch="2.8.0+cu128",
        passed=True,
        exact=True,
        settings="a0d24632380089a8d2c4523ba7c4628bafcc63795397b4c8cb91bdf4aa166f19",
        initial=dict(teacher=pin("teacher"), initial=state(0)),
        updates={name: record(count) for name, count in zip(names, counts, strict=True)},
        comparisons={
            k: dict(EQUAL, tensors=EQUAL.copy(), scalars=EQUAL.copy())
            for k in ("nr_vs_n2", "c1_vs_n1", "c2_vs_n2", "cr_vs_n2", "cr_vs_c2")
        },
        instrumented=events,
        workers=workers,
        allocation=dict(model="NVIDIA H100 80GB HBM3", count=8, capacity=80 << 30, allocator=0.947),
    )


class Review(TestCase):
    def test_valid_and_redacted(self):
        raw = fixture()
        before = deepcopy(raw)
        out = validate(raw)
        self.assertEqual(raw, before)
        self.assertTrue(out["exact"] and out["passed"] and out["synthetic"])
        self.assertFalse(out["approved"])
        self.assertEqual(out["max_worker_seconds"], 20.0)
        self.assertEqual(out["memory"]["rank_samples"], 48)
        self.assertEqual(out["memory"]["peak_board_estimate_bytes"], 27 * GB)
        self.assertEqual(out["updates"]["cr"]["metrics"]["objective"], 9.92)
        self.assertEqual(out, validate(json.loads(json.dumps(raw, sort_keys=True))))
        text = json.dumps(out, allow_nan=False)
        self.assertEqual(set(re.findall("[0-9a-f]{64}", text)), set(DATA))
        for key in (
            "start_ns",
            "end_ns",
            "rank",
            "credit_hours",
            "inputs",
            "weights",
            "throughput",
        ):
            self.assertNotIn(f'"{key}"', text)

    def test_scalar_failure_is_visible(self):
        raw = fixture()
        raw["updates"]["c1"]["metrics"]["background"] = 0.75
        bad = dict(passed=False, exact=False, max_abs=0.25, max_fraction=0.25 / 0.0015)
        pair = raw["comparisons"]["c1_vs_n1"]
        pair.update(bad, scalars=bad.copy())
        raw.update(exact=False, passed=False)
        out = validate(raw)
        self.assertFalse(out["passed"] or out["exact"])
        self.assertEqual(out["scalars"], bad)
        self.assertEqual(out["tensors"], EQUAL)
        pair["scalars"]["max_fraction"] += 0.1
        with self.assertRaises(ValueError):
            validate(raw)

    def test_signed_zero_and_numerical_tensor_error(self):
        for absolute in (0.0, 2**-20, 2**-15):
            ratio = absolute / 1e-5
            raw = fixture()
            raw["updates"]["nr"]["local"][6]["sha256"] = pin("different")
            diff = dict(exact=False, passed=ratio <= 1, max_abs=absolute, max_fraction=ratio)
            raw["comparisons"]["nr_vs_n2"].update(diff, tensors=diff.copy())
            raw.update(exact=False, passed=ratio <= 1)
            out = validate(raw)
            self.assertEqual(out["tensors"], diff)
            self.assertEqual(out["passed"], ratio <= 1)
            raw["comparisons"]["nr_vs_n2"]["tensors"]["passed"] = ratio > 1
            with self.assertRaises(ValueError):
                validate(raw)

    def test_duplicate_reference_consistency(self):
        raw = fixture()
        raw["updates"]["cr"]["state"]["moments"]["sha256"] = pin("drift")
        raw.update(exact=False, passed=True)
        for k in ("cr_vs_n2", "cr_vs_c2"):
            d = dict(passed=True, exact=False, max_abs=5e-6, max_fraction=0.5)
            raw["comparisons"][k].update(d, tensors=d.copy())
        self.assertTrue(validate(raw)["passed"])
        d = raw["comparisons"]["cr_vs_c2"]
        d["tensors"]["max_fraction"] = d["max_fraction"] = 0.49
        with self.assertRaises(ValueError):
            validate(raw)

    def test_mutations(self):
        for path, value in (
            ("approved", 0),
            ("credit_hours", False),
            ("world", 2),
            ("arm", "D1"),
            ("torch", ""),
            ("settings", pin("other")),
            ("unexpected", "extra"),
            ("steps.1", 10883),
            ("optimizer_counts.1", 1),
            ("initial.teacher", ""),
            ("initial.initial.moments", inventory("extra")),
            ("initial.initial.weights.tensors", 240),
            ("updates.n1.state.weights.elements", 200693443),
            ("updates.n2.identity.count", 1),
            ("updates.n2.state.trainable", 236),
            ("updates.nr.state.moments.elements", 401054086),
            ("updates.n2.state.preclip.tensors", 0),
            ("updates.n1.state.clipped.elements", True),
            ("updates.c2.identity.inputs.7.1.index", 7),
            ("updates.nr.identity.inputs.1.0.sync", 0),
            ("updates.c1.identity.inputs.2.0.inputs", pin("other")),
            ("updates.n1.identity.inputs.0.1.seed", 0),
            ("updates.n2.identity.data", DATA[0]),
            ("updates.n1.identity.groups", pin("other")),
            ("updates.n1.local.0.sha256", pin("local10883/1")),
            ("updates.c2.metrics.grad", math.inf),
            ("updates.c2.metrics.background", math.nan),
            ("updates.cr.metrics.objective", 10.0),
            ("updates.n1.metrics.lr", LR[1]),
            ("updates.n1.metrics.answer_count", 16),
            ("updates.nr.local", []),
            ("comparisons.nr_vs_n2.exact", False),
            ("comparisons.c1_vs_n1.passed", 1),
            ("comparisons.cr_vs_c2.tensors.max_fraction", math.inf),
            ("comparisons.cr_vs_n2.tensors.max_abs", 1e-6),
            ("exact", False),
            ("passed", False),
            ("workers.2.duration_ns", True),
            ("workers.3.duration_ns", 1),
            ("allocation.count", 4),
            ("allocation.capacity", 79 * GB),
            ("allocation.model", "mock H100"),
            ("instrumented.0.name", "c1"),
            ("instrumented.1.rows.0.rank", 1),
            ("instrumented.2.rows.4.seconds", 3.0),
            ("instrumented.3.peaks.passed", 1),
            ("instrumented.4.peaks.mean_busy_fraction", 0.3),
            ("instrumented.5.peaks.seconds", 2.0),
        ):
            with self.subTest(path=path):
                raw = fixture()
                item = raw
                *keys, key = [int(s) if s.isdigit() else s for s in path.split(".")]
                for k in keys:
                    item = item[k]
                item[key] = value
                with self.assertRaises(ValueError):
                    validate(raw)

    def test_mig_and_internally_consistent_small_device(self):
        raw = fixture()
        raw["allocation"]["model"] += " MIG 7g.80gb"
        with self.assertRaisesRegex(ValueError, "full H100"):
            validate(raw)
        raw = fixture()
        raw["allocation"]["capacity"] = 40 << 30
        for event in raw["instrumented"]:
            for r in event["rows"]:
                r.update(total=40 << 30, free=(40 << 30) - r["used"])
            event["peaks"] = summarize(event["rows"], 1.875)
        with self.assertRaisesRegex(ValueError, "full H100"):
            validate(raw)

    def test_live_snapshots_require_memory_on_each_rank(self):
        for field in ("current", "allocated"):
            raw = fixture()
            event = raw["instrumented"][2]
            row = event["rows"][6]
            row[field] = 5_947_402_312
            event["peaks"] = summarize(event["rows"], 1.875)
            validate(raw)
            row[field] -= 1
            with self.assertRaisesRegex(ValueError, "captured rows"):
                validate(raw)

    def test_memory_limits_and_partial_usage(self):
        raw = fixture()
        event = raw["instrumented"][-1]
        event["rows"][5]["busy"] = None
        event["peaks"] = summarize(event["rows"], 1.875)
        out = validate(raw)
        self.assertEqual(out["memory"]["busy_rank_samples"], 47)
        self.assertIsNone(out["memory"]["mean_busy_fraction"])
        event["rows"][3]["reserved"] = 82 * GB
        event["peaks"] = summarize(event["rows"], 1.875)
        self.assertFalse(event["peaks"]["passed"])
        with self.assertRaises(ValueError):
            validate(raw)

    def test_clocks_and_complete_roster(self):
        for delay, duration in ((18 * GB, 20 * GB), (0, 10 * GB)):
            raw = fixture()
            worker = raw["workers"][1]
            worker["start_ns"] += delay
            worker.update(duration_ns=duration, end_ns=worker["start_ns"] + duration)
            with self.assertRaises(ValueError):
                validate(raw)
        for field in ("workers", "instrumented", "comparisons", "updates"):
            raw = fixture()
            if type(raw[field]) is list:
                raw[field].pop()
            else:
                raw[field].popitem()
            with self.assertRaises(ValueError):
                validate(raw)
