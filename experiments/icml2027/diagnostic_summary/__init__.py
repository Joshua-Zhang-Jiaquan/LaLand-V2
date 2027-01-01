"""Report an independently replayed, synthetic D2 hardware comparison."""
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from re import fullmatch

from sustained_rate import _window

WORK = 16 * 131072
REQUIRED = 131558
PAIR = {
    "nr_vs_n2": "Native restart vs native 2",
    "c1_vs_n1": "Candidate 1 vs native 1",
    "c2_vs_n2": "Candidate 2 vs native 2",
    "cr_vs_n2": "Candidate restart vs native 2",
    "cr_vs_c2": "Candidate restart vs candidate 2",
}
UPDATES = ("n1", "n2", "nr", "c1", "c2", "cr")
SECTIONS = {
    "input_setup": "Input and setup", "targets": "Teacher targets",
    "forward": "Student forward", "backward": "Backward",
    "clip": "Clip", "optimizer": "Optimizer",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent synthetic diagnostic")


def near(v, w):
    require(all(type(x) in (float, int) and isfinite(x) for x in (v, w))
            and isclose(v, w, rel_tol=1e-11, abs_tol=1e-10))


def load(path, pin):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == pin)
    envelope = json.loads(raw)
    require(set(envelope) == {"summary", "receipt"}
            and fullmatch(r"[0-9a-f]{64}", envelope["receipt"]))
    return envelope["summary"]


def _common(s):
    require(s["synthetic"] is True and s["approved"] is False and
            (s["arm"], s["seed"], s["width"]) == ("D2", 42, 131072))
    require(0 < s["max_worker_seconds"] < 7201)


def _memory(m, n):
    require(m["rank_samples"] == n and 0 <= m["busy_rank_samples"] <= n)
    require(0 < m["allocated_peak_bytes"] <= m["active_peak_bytes"]
            <= m["reserved_peak_bytes"] <= m["peak_board_estimate_bytes"])
    require(0 < m["max_reserved_fraction"] <= m["peak_board_fraction"] <= 1
            and 0 < m["mean_end_board_fraction"] <= 1)
    if m["busy_rank_samples"] != n:
        require(m["mean_busy_fraction"] is None)
    else:
        require(0 <= m["mean_busy_fraction"] <= 1)
    return m["max_reserved_fraction"] <= 0.947 and m["peak_board_fraction"] < 0.968


def validate_arithmetic(s):
    _common(s)
    require(s["version"] == "generated-device-summary-v1" and s["world"] == 8
            and s["batch"] == 16 and s["teacher_source"] == "fresh"
            and s["teacher_seed"] == 42 and s["max_worker_seconds"] <= 1802)
    require(set(s["updates"]) == set(UPDATES) and set(s["comparisons"]) == set(PAIR))
    require(_memory(s["memory"], 48))
    events = []
    for key in UPDATES:
        record = s["updates"][key]
        require(record["count"] == (1 if key.endswith("1") else 2)
                and record["step"] == 10882 + record["count"]
                and isfinite(record["metrics"]["objective"]))
        p = record["peaks"]
        require(p["passed"] is True and _memory(p, 8) and p["seconds"] > 0)
        events.append(p)
    for k in ("reserved_peak_bytes", "peak_board_estimate_bytes", "allocated_peak_bytes",
              "max_reserved_fraction", "peak_board_fraction"):
        near(s["memory"][k], max(e[k] for e in events))
    require(fsum(e["seconds"] for e in events) <= s["max_worker_seconds"] + 1e-6)
    z = s["comparisons"]
    for pair, result in z.items():
        a, b = pair.split("_vs_")
        require(s["updates"][a]["data"] == s["updates"][b]["data"])
        if result["scalars"]["exact"]:
            require(s["updates"][a]["metrics"] == s["updates"][b]["metrics"])
        parts = [result[k] for k in ("scalars", "tensors")]
        for p in parts:
            require(type(p["exact"]) is bool and 0 <= p["max_abs"] < float("inf")
                    and 0 <= p["max_fraction"] < float("inf")
                    and p["passed"] is (p["max_fraction"] <= 1)
                    and (not p["exact"] or p["max_abs"] == p["max_fraction"] == 0))
        _merge(parts, result)
    _merge(z.values(), s)
    for k in ("tensors", "scalars"):
        _merge([result[k] for result in z.values()], s[k])


def _merge(parts, out):
    for k in ("max_fraction", "max_abs"):
        near(out[k], max(p[k] for p in parts))
    for k in ("exact", "passed"):
        require(out[k] is all(p[k] for p in parts))


def _clock(v):
    blocks = v["block_seconds"]
    require(len(blocks) == 10 and all(0 < t < 7200 for t in blocks))
    near(v["seconds"], fsum(blocks))
    near(v["positions_per_second"], WORK * 100 / v["seconds"])
    near(v["h100_hours"], 8 * v["seconds"] / 3600)
    near(v["first_40_positions_per_second"], WORK * 40 / fsum(blocks[:4]))
    near(v["last_40_positions_per_second"], WORK * 40 / fsum(blocks[-4:]))
    lo, hi = v["ci95"]
    require(0 < v["min_block_positions_per_second"] <= lo <= hi
            <= v["max_block_positions_per_second"])
    # A rounded block may differ by one tick from the raw trace. Recheck
    # both weighted percentile ranks up to published float precision.
    ticks = [t.as_integer_ratio() for t in blocks]
    scale = max(d for _, d in ticks)
    independent = _window([n * (scale // d) for n, d in ticks], scale)
    for name in ("min_block_positions_per_second", "max_block_positions_per_second"):
        near(v[name], independent[name])
    for got, ref in zip(v["ci95"], independent["ci95"], strict=True):
        near(got, ref)


def validate_timing(s):
    _common(s)
    require(s["version"] == "sustained-summary-v1" and s["mode"] == "state_device"
            and s["credit_hours"] == 0 and s["total_positions"] == WORK * 120
            and 0 < s["launcher_seconds"] <= 7200)
    require(s["max_worker_seconds"] <= s["launcher_seconds"] + 2)
    ok = _memory(s["memory"], 960)
    measured_ok = _memory(s["measured_memory"], 800)
    require(s["cap_passed"] is ok and (not ok or measured_ok))
    for k in ("max_reserved_fraction", "peak_board_fraction", "reserved_peak_bytes",
              "allocated_peak_bytes", "peak_board_estimate_bytes"):
        require(s["memory"][k] >= s["measured_memory"][k])
    prefix = s["first_two"]
    require(len(prefix) == 2 and all(type(x[k]) is bool for x in prefix for k in ("state", "metrics")))
    require(s["matches_arithmetic"] is all(x["state"] and x["metrics"] for x in prefix))
    require(s["usable_for_feasibility"] is (ok and s["matches_arithmetic"]))
    t = s["rates"]
    require((t["first"], t["last"], t["warmup"], t["measured"]) == (21, 120, 20, 100)
            and t["positions"] == 100 * WORK and t["ranks"] == 8
            and t["width"] == 131072 and t["batch"] == 16 and t["positions_per_update"] == WORK)
    for name in ("synchronized", "wall"):
        _clock(t[name])
    require(t["synchronized"]["seconds"] <= t["wall"]["seconds"] + 1e-6
            and t["wall"]["seconds"] <= s["max_worker_seconds"] + 2)
    phases = s["warmup_sections"]
    require((phases["first"], phases["last"], phases["updates"], phases["ranks"]) == (9, 16, 8, 8))
    for tag, n in (("all", 64), ("slowest", 8)):
        v = phases[tag]
        require(v["observations"] == n and v["rank_seconds"] > 0
                and set(v["phases"]) == set(SECTIONS))
        near(v["coverage"], v["event_seconds"] / v["rank_seconds"])
        near(fsum(x["mean_ms"] for x in v["phases"].values()) * n / 1e3, v["event_seconds"])
        near(fsum(x["share"] for x in v["phases"].values()), 1.)
        for x in v["phases"].values():
            near(x["rank_share"], x["share"] * v["coverage"])
    sensitivity = phases["sensitivity"]
    near(sensitivity["seconds"], phases["slowest"]["rank_seconds"])
    for k in SECTIONS:
        v = sensitivity["scenarios"][k]
        for tag in ("half", "zero"):
            near(v[tag]["saved_fraction"], 1.0 - v[tag]["seconds"] / sensitivity["seconds"])
        require(0 <= v["half"]["saved_fraction"] <= v["zero"]["saved_fraction"] <= 1)
