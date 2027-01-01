"""Fixed-checkpoint interventions on ordinary development suffixes."""

from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PROTOCOL = "101df6f46d7e74d49ea907df8e1d988bfbacf73199cd9ccfe2190e6cc15f0b5e"
CASES = "0ba7384a55db25492083cab59fee4d602cb1850cde54abe528c53f8491a6500e"
STEP = 11778
ARMS = ("F2", "H2")
WIDTHS = {"short": 4096, "long": 16384}
AUDIT = (0, 64, 128, 192)
KEYS = ("long", "short")


def need(t, reason):
    if not t:
        raise ValueError(reason)


def valid(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s) is not None


def fingerprint(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def fetch(path, pin):
    need(
        valid(pin) and path.is_file() and not path.is_symlink(),
        "missing or redirected source",
    )
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, "unverified content")
    return json.loads(raw)


def snapshot(arm, pin):
    need(
        arm in ARMS
        and sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == PROTOCOL,
        "invalid protocol",
    )
    snap = fetch(
        HERE.parent / "boundary_snapshot" / "evidence" / f"{arm}-{STEP}.json", pin
    )
    need(
        snap["arm"] == arm
        and snap["step"] == STEP
        and snap["width"] == 524288
        and snap["seed"] == 42
        and snap["reported_gate"] is True
        and snap["positions"] == 10**10
        and valid(snap["checkpoint"]),
        "wrong endpoint",
    )
    return snap


def discrepancy(rows, ref):
    need(len(rows) == len(ref) == 256, "incomplete panel")
    ans = {}
    for k in WIDTHS:
        x = [r[k]["live"] for r in rows]
        y = [r[k]["nll"] for r in ref]
        need(
            all(type(v) is float and isfinite(v) and v > 0 for v in x + y),
            "invalid live loss",
        )
        d = [a - b for a, b in zip(x, y, strict=True)]
        ans[k] = dict(
            training_report=fsum(y) / 256,
            cpu_minus_report=fsum(d) / 256,
            max_abs=max(map(abs, d)),
            mean_abs=fsum(map(abs, d)) / 256,
        )
    return ans


def validate(data):
    from .stats import check

    need(
        set(data) == {"header", "receipt", "audit", "summary", "drift"}
        and valid(data["receipt"]),
        "unknown summary",
    )
    h = data["header"]
    need(
        set(h)
        == {
            "arm",
            "step",
            "checkpoint",
            "boundary",
            "cases",
            "source",
            "seed",
            "precision",
            "protocol",
            "torch",
            "implementation",
        },
        "wrong header",
    )
    snap = snapshot(h["arm"], h["boundary"])
    need(
        h["step"] == STEP
        and h["checkpoint"] == snap["checkpoint"]
        and h["cases"] == CASES
        and h["seed"] == 42
        and h["protocol"] == PROTOCOL
        and h["precision"] == "cpu-bf16"
        and valid(h["implementation"])
        and h["source"] == snap["sidecars"]["development"]
        and type(h["torch"]) is str
        and h["torch"]
        and data["audit"]
        == {
            "documents": len(AUDIT),
            "widths": 2,
            "scores_per_document_and_width": 8,
            "matched": True,
        },
        "wrong method or checkpoint",
    )
    check(data["summary"])
    need(set(data["drift"]) == set(WIDTHS), "wrong width")
    for k, r in data["drift"].items():
        need(
            set(r) == {"max_abs", "mean_abs", "cpu_minus_report", "training_report"}
            and all(type(v) is float and isfinite(v) for v in r.values())
            and r["training_report"] > 0
            and r["max_abs"] >= r["mean_abs"] >= abs(r["cpu_minus_report"]) - 1e-12,
            "invalid discrepancy",
        )
        need(
            isclose(
                data["summary"]["losses"][k]["live"]["mean"],
                r["training_report"] + r["cpu_minus_report"],
                rel_tol=0,
                abs_tol=1e-10,
            ),
            "inconsistent baseline",
        )
    need(
        isclose(
            data["drift"]["long"]["training_report"],
            snap["development_nll"],
            rel_tol=0,
            abs_tol=1e-10,
        ),
        "wrong reported anchor",
    )
    return data
