"""Audit aggregate controls without loading a GPU or reading per-example data."""
from math import isclose, isfinite

from generated_device.verify_result import validate as validate_core

from . import settings
from .entry import canonical, pin, require

KEYS = ("local", "preclip", "clipped", "weights", "moments")
PAIRS = ("nr_vs_n2", "c1_vs_n1", "c2_vs_n2", "cr_vs_n2", "cr_vs_c2")
ATTN = ("attention_initial", "attention_carry")
STUDIES = (*ATTN, "pages_unique", "pages_repeated")
POLICIES = ("default", "deterministic", "math", "deterministic_math")
SCAN = ("128", "129", "257", "embedding")
CHANNEL = ("forward", "backward")
NUMERICAL = ("passed", "exact", "max_abs", "max_fraction")


def _keys(d, keys):
    require(type(d) is dict and d.keys() == set(keys), "observation schema")


def _finite(*values):
    require(all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in values),
            "nonfinite or negative measurement")


def _observed(d, strict):
    _keys(d, ("hash_equal", "max_abs", "max_fraction"))
    _finite(d["max_abs"], d["max_fraction"])
    require(type(d["hash_equal"]) is bool
            and (not strict or d["hash_equal"])
            and (not d["hash_equal"] or d["max_abs"] == d["max_fraction"] == 0)
            and (d["max_abs"] == 0) == (d["max_fraction"] == 0), "repeated VJP changed")


def prelude(d, tiny=False):
    """Unsupported controls cannot be used to excuse an unstable selected implementation."""
    _keys(d, ("vjp", "scans"))
    v = d["vjp"]
    _keys(v, ("version", "device", "tiny", "seed", "repeats", "cases", "complete"))
    require(v["version"] == "isolated-vjp-v1" and v["tiny"] is tiny
            and v["device"] == ("cpu" if tiny else "cuda")
            and (v["seed"], v["repeats"]) == (42, 3), "unexpected isolated protocol")
    _keys(v["cases"], STUDIES)
    complete = True
    for name, cells in v["cases"].items():
        _keys(cells, POLICIES if name in ATTN else POLICIES[:2])
        for mode, cell in cells.items():
            if cell.get("status") == "unsupported":
                _keys(cell, ("status", "reason"))
                require(mode == "deterministic_math" and
                        cell["reason"] in ("workspace", "determinism"), "unsupported required cell")
                complete = False
                continue
            _keys(cell, ["status", "backends", *CHANNEL] +
                  (["vs_default"] if mode != "default" else []))
            b = cell["backends"]
            require(cell["status"] == "ok" and type(b) is list and len(b) == 1
                    and (b[0] in ("decomposed", "cudnn", "flash", "efficient", "unknown")
                         if name in ATTN else b == ["page_read"])
                    and (not mode.endswith("math") or b[0] in ("unknown", "decomposed")),
                    "invalid observation or attention backend")
            for key in CHANNEL:
                _observed(cell[key], strict=mode == "deterministic")
            if mode != "default":
                _keys(cell["vs_default"], CHANNEL)
                for p in cell["vs_default"].values():
                    _observed(p, strict=False)
    require(v["complete"] is complete, "unsupported cell count")
    _keys(d["scans"], SCAN)
    for cell in d["scans"].values():
        _keys(cell, CHANNEL)
        for p in cell.values():
            _observed(p, strict=True)


def _single(item, after, before, key):
    _keys(item, ("category", "tensors", "elements", *NUMERICAL, "different_tensors",
                 "different_elements", "failed_tensors", "violations", "first_failure",
                 "worst_failure", "reference_l2", "current_l2", "error_l2", "relative_l2"))
    require(item["category"] == key and all(type(item[k]) is int for k in (
        "tensors", "elements", "different_tensors", "different_elements",
        "failed_tensors", "violations")), "invalid category or counts")
    n, m = item["tensors"], item["elements"]
    diff, miss = item["different_tensors"], item["failed_tensors"]
    delta, bad = item["different_elements"], item["violations"]
    a, b = item["max_abs"], item["max_fraction"]
    x, y, z = (item[k + "_l2"] for k in ("reference", "current", "error"))
    _finite(x, y, z, a, b)
    exact, passed = item["exact"], item["passed"]
    require(n == after["tensors"] == before["tensors"]
            and m == after["elements"] == before["elements"]
            and 0 <= miss <= diff <= n <= m and miss <= bad <= delta <= m and diff <= delta
            and (bad == 0) == (miss == 0)
            and exact is (after["sha256"] == before["sha256"]) and exact is (diff == 0)
            and exact is (delta == 0) and (not exact or a == b == 0)
            and passed is (bad == 0) and passed is (b <= 1)
            and (a == 0) == (b == 0) == (z == 0)
            and a <= z * (1 + 1e-11)
            and abs(x - y) <= z + 1e-11 * max(1, x, y)
            and z <= (x + y) * (1 + 1e-11), "inconsistent discrepancy evidence")
    ratio = item["relative_l2"]
    if not x and z:
        require(ratio is None, "expected undefined relative error")
    else:
        _finite(ratio)
        require(isclose(ratio, z / x if x else 0., rel_tol=1e-11), "wrong relative error")
    for k in ("first_failure", "worst_failure"):
        tag = item[k]
        if passed:
            require(tag is None, "invented failure")
            continue
        _keys(tag, ("kind", "tensor_id"))
        permitted = (("exp_avg", "exp_avg_sq", "step") if key == "moments"
                     else ("parameter", "buffer") if key == "weights" else ("gradient",))
        require(pin(tag["tensor_id"]) and tag["kind"] in permitted, "invalid attribution")


def comparisons(report, observations):
    """Reconstruct every pair maximum from all local and shared summaries."""
    n = report["world"]
    require(type(observations) is list and len(observations) == n, "rank roster")
    _keys(report["comparisons"], PAIRS)
    for pair in PAIRS:
        a, b = (report["updates"][k] for k in pair.split("_vs_"))
        rows = []
        for rank, values in enumerate(observations):
            _keys(values, PAIRS)
            record = values[pair]
            _keys(record, KEYS if rank == 0 else ("local",))
            for key, item in record.items():
                def source(update):
                    return update["local"][rank] if key == "local" else update["state"][key]
                _single(item, source(a), source(b), key)
                rows.append(item)
        combined = dict(passed=all(x["passed"] for x in rows),
                        exact=all(x["exact"] for x in rows),
                        max_abs=max(x["max_abs"] for x in rows),
                        max_fraction=max(x["max_fraction"] for x in rows))
        require(canonical(combined) == canonical(report["comparisons"][pair]["tensors"]),
                "attribution disagrees with original comparator")


def separate(report):
    core = report.copy()
    extra = core.pop("stability", None)
    _keys(extra, ("settings", "preflight", "witnesses"))
    settings.validate(extra["settings"])
    probes = extra["preflight"]
    require(type(probes) is list and len(probes) == 8, "missing probes")
    for study in probes:
        prelude(study)
    return core, extra


def validate(report):
    core, extra = separate(report)
    summary = validate_core(core)
    comparisons(core, extra["witnesses"])
    return summary


def validate_timing(report, arithmetic):
    from sustained_protocol import validate as timing

    previous, tests = separate(arithmetic)
    require(validate(arithmetic)["passed"], "failed arithmetic prerequisite")
    observed = report.copy()
    flags = observed.pop("stability", None)
    settings.validate(flags)
    require(canonical(flags) == canonical(tests["settings"]), "changed policy")
    return timing(observed, previous)
