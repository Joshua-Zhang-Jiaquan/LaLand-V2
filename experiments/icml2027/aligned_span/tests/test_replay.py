"""Generated receipts with artificial clocks. No checkpoints or observed records."""

from copy import deepcopy
from fractions import Fraction
from statistics import median
from unittest import TestCase
from unittest.mock import patch

from reader_cost import ORDERS
from aligned_span import (
    CONFIG,
    OPS,
    HEADER,
    PREFIX,
    digest,
    timeline,
    work,
    verify,
    validate_audit,
    files,
)
from aligned_span.stats import PAIRS, PARTS, summarize
from aligned_span.table import tables


def fixture():
    layout = dict(
        source_storage_bytes=4112,
        additional_storage_bytes=2112,
        prepared_bf16_values=1000,
        retained_fp32_values=28,
        parameter_objects=16,
        buffer_objects=0,
    )
    audit = {}
    refs = {}
    dense = {}

    def numbers(weight=0, calls=0, other=100):
        return dict(table_casts=calls, weight_cast_values=weight, other_cast_values=other)

    for mode in ("repeat", "clean"):
        group = {}
        for k, (width, n) in CONFIG.items():
            marker = digest([mode, k])
            obs = dict(
                accepted=64,
                active=64 if mode == "repeat" else 0,
                posterior_nll=0.7,
                signature=marker,
                prefix=width,
                lexical=PREFIX,
                prefill_queries=0,
                decode_queries=n * 2,
            )
            if mode == "repeat":
                refs[k] = deepcopy(obs)
            if k == "D":
                dense[mode] = dict(common=dict(observed=deepcopy(obs)), traces=dict(A=marker))
            group[k] = {}
            for name in ("native", "prepared"):
                fast = name == "prepared"
                w = work(k, fast)
                group[k][name] = dict(
                    result=dict(
                        work=w, observed=deepcopy(obs), layout=deepcopy(layout) if fast else None
                    ),
                    projections=dict.fromkeys(OPS, 64 if fast else 2048),
                    trace=marker,
                    commits=[digest([marker, i]) for i in (0, 1)],
                    timeline=timeline(width, PREFIX),
                    scratch=[w["block_kv_peak_bytes"]] * 2,
                    setup=numbers(1000, 1, 0) if fast else None,
                    forward=numbers() if fast else numbers(5000000000, 64),
                )
        audit[mode] = group
    expected = validate_audit(audit, refs, dense, layout)
    events = []
    current = [1000, 2000]
    for i, order in enumerate(("ABCD", *ORDERS)):
        group = []
        for k in order:
            f = ord(k) - 64
            cs = [i + f, f * f, 2 * f + i, f + 10, 1]
            if not i:
                cs[-1] = 100000
            ws = [i + 1 + 2 * c for c in cs]
            current = [v + 100 for v in current]
            stamps = [current]
            for a, b in zip(cs, ws):
                current = [current[0] + a, current[1] + b]
                stamps.append(current)
            group.append(dict(path=k, cpu=cs, wall=ws, stamps=stamps, result=deepcopy(expected[k])))
        events.append(group)
    data = dict(
        **HEADER,
        files=files(),
        runtime=dict.fromkeys(("python", "numpy", "torch", "cpu_capability"), "test"),
        audit=audit,
        trials=events,
        report=summarize(events, expected)
    )
    return data, (refs, dense, layout)


class Replay(TestCase):
    def setUp(self):
        self.data, reference = fixture()
        baseline = patch("aligned_span.baseline", return_value=reference)
        baseline.start()
        self.addCleanup(baseline.stop)

    def test_independent_paired_ratios(self):
        got, _ = verify(self.data)

        def parts(e):
            return (e[0], e[1], sum(e[:2]), e[2], sum(e[:3]), e[3], sum(e[2:4]), e[4], sum(e))

        for clock in ("cpu", "wall"):
            for p in PAIRS:
                for j, name in enumerate(PARTS):
                    values = []
                    for block in self.data["trials"][1:]:
                        times = {e["path"]: parts(e[clock])[j] for e in block}
                        values.append(Fraction(times[p[0]], times[p[1]]))
                    r = got[clock]["ratios"][p][name]
                    self.assertEqual(r["values"], list(map(float, values)))
                    self.assertAlmostEqual(r["median"], float(median(values)))
                    self.assertEqual(
                        (r["minimum"], r["maximum"]), (float(min(values)), float(max(values)))
                    )
        text = "\n".join(tables(self.data))
        for key in PAIRS:
            self.assertIn("/".join(key), text)

    def test_reject_changed_timing(self):
        for key in ("warmup", "stamp", "order", "overlap", "duration", "report", "source"):
            with self.subTest(key=key):
                x = deepcopy(self.data)
                a = x["trials"][0][0]
                if key == "warmup":
                    a["result"]["observed"]["active"] = 0
                elif key == "stamp":
                    a["stamps"][1][0] += 1
                elif key == "order":
                    x["trials"][1].reverse()
                elif key == "overlap":
                    e = x["trials"][1][0]
                    for pair in e["stamps"]:
                        pair[0] -= 1000
                elif key == "duration":
                    a["wall"][-1] = 0
                elif key == "source":
                    x["files"].pop("fixed_attention/__init__.py")
                else:
                    x["report"]["cpu"]["ratios"]["DA"]["total"]["median"] += 1
                with self.assertRaises(ValueError):
                    verify(x)

    def test_reject_changed_inspection(self):
        for key in (
            "trace",
            "timeline",
            "commits",
            "layout",
            "query",
            "scratch",
            "work",
            "cast",
            "setup",
            "signature",
        ):
            with self.subTest(key=key):
                x = deepcopy(self.data)
                e = x["audit"]["clean"]["B"]["prepared"]
                if key in ("trace", "timeline"):
                    e[key] = "0" * 64
                elif key == "commits":
                    e[key].reverse()
                elif key == "layout":
                    e["result"]["layout"]["retained_fp32_values"] = 0
                elif key == "query":
                    e["result"]["observed"]["decode_queries"] -= 2
                elif key == "scratch":
                    e[key][1] += 1
                elif key == "work":
                    e["projections"]["out"] = 2048
                elif key == "cast":
                    e["forward"]["table_casts"] = 1
                elif key == "setup":
                    e["setup"]["weight_cast_values"] += 1
                else:
                    e["result"]["observed"]["signature"] = "0" * 64
                with self.assertRaises(ValueError):
                    verify(x)
