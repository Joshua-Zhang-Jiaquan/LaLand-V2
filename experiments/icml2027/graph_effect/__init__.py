"""Public, case-free D2 decoder replay evidence."""

from hashlib import sha256
from math import isclose
import json
from pathlib import Path

from diagnostic_summary import UPDATES, validate_arithmetic, validate_timing
from generated_device.verify_result import _DATA, _LR, _SCORES, _merge, _same
from stable_device.entry import canonical, pin, require
from sustained_protocol import _metrics

ROOT = Path(__file__).resolve().parents[1] / "stable_device"
BASE = {
    "arithmetic": "0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668",
    "timing": "dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0",
}
HISTORY = {k: "c" + k[1] for k in UPDATES}
SNAPSHOTS = ("1", "2", "120")


def read(path, digest):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == digest, "changed input")
    value = json.loads(raw)
    require(type(value) is dict and canonical(value) + b"\n" == raw, "expected canonical JSON")
    return value


def envelope(path, digest):
    d = read(path, digest)
    require(set(d) == {"summary", "receipt"} and pin(d["receipt"]), "expected replay envelope")
    return d


def arithmetic(s):
    """Recompute all scalar distances. Tensor bounds require the recorded witnesses."""
    validate_arithmetic(s)
    for row in s["updates"].values():
        _metrics(row["metrics"], row["count"])
        require(row["data"] == _DATA[row["step"]] and row["metrics"]["lr"] == _LR[row["step"]],
                "changed generated inputs or learning rate")
    for key, pair in s["comparisons"].items():
        a, b = (s["updates"][k]["metrics"] for k in key.split("_vs_"))
        values = [(a[k], b[k]) for k in _SCORES]
        ratio = max(abs(x-y) / max(1e-5, 0.002 * max(x, y)) for x, y in values)
        scalars = dict(passed=all(isclose(x, y, rel_tol=.002, abs_tol=1e-5) for x, y in values),
                       exact=a == b,
                       max_abs=max(abs(x-y) for x, y in values), max_fraction=ratio)
        require(_same(scalars, pair["scalars"]), "changed scalar distances")
        tensor = pair["tensors"]
        require(type(tensor["max_abs"]) is type(tensor["max_fraction"]) is float
                and (tensor["max_abs"] == 0) == (tensor["max_fraction"] == 0)
                and tensor["max_fraction"] <= tensor["max_abs"] / 1e-5
                and _same(pair, dict(**_merge([tensor, scalars]), scalars=scalars, tensors=tensor)),
                "inconsistent tensor bounds")
    require(_same({k: s[k] for k in ("exact", "passed", "max_abs", "max_fraction")},
                  _merge(s["comparisons"].values())), "changed arithmetic totals")
    for key in ("scalars", "tensors"):
        require(_same(s[key], _merge([p[key] for p in s["comparisons"].values()])),
                "inconsistent category totals")


def timing(s):
    validate_timing(s)
    rates = s["rates"]
    require(_same(rates["bootstrap"], dict(blocks=10, updates_per_block=10, vectors=92378,
                                            resamplings=10**10))
            and all(set(d) == {"metrics", "state"} for d in s["first_two"])
            and rates["synchronized"]["seconds"] < rates["all_update_seconds"]
            <= rates["worker_seconds"] + 1e-6
            and rates["worker_seconds"] <= s["max_worker_seconds"] + 1e-6
            and rates["wall"]["seconds"] < rates["worker_seconds"]
            and all(a <= b + 1e-7 for a, b in zip(rates["synchronized"]["block_seconds"],
                                                  rates["wall"]["block_seconds"], strict=True)),
            "changed timing design or clocks")


def reference(timed):
    base = {k: envelope(ROOT / (k + ".json"), v) for k, v in BASE.items() if timed or k != "timing"}
    arithmetic(base["arithmetic"]["summary"])
    require(base["arithmetic"]["summary"]["exact"] is True, "inexact baseline")
    if timed:
        timing(base["timing"]["summary"])
        require(base["timing"]["summary"]["usable_for_feasibility"], "unusable baseline")
    return base
