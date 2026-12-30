"""Verify published numerical and timing aggregates using only the standard library."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .checks import compare_pair, require
from .scalar import audit

HERE = Path(__file__).resolve().parent
ORACLE = "8e27ff933ae6c13e9044e07c13956707089bfc8318dbf855528288e773d5279d"
PINS = {
    "scalar.json": "579a1eda188d41e6a88190c5636039a45897e16285876e10b01c192e598da1a9",
    "stress.json": "cf05044d44cbde296c7db907fed795165edd8f9144ebe89e3adb053be5be2e3a",
    "timing-a.json": "62396280abb1af1178d2691eb7389f74d2b99a4d4f6e4bf8128a191f57202e08",
    "timing-b.json": "faadbe72e3936de88d7a37650f6a7852b0d29b4943bce7dcaa284bb621c285e0",
}
CUTS = ("single", "pairs")
MODES = ("fp32_pages", "fp64_pages")


def read(name):
    p = HERE / "evidence" / name
    raw = p.read_bytes()
    require(not p.is_symlink() and sha256(raw).hexdigest() == PINS[name], "verification digest")
    return json.loads(raw)


def reduction(rows, key=""):
    if isinstance(rows[0], dict):
        keys = set().union(*rows)
        if any(keys - set(row) - {"forget", "write"} for row in rows):
            raise ValueError("missing term")
        return {k: reduction([row[k] for row in rows if k in row], k) for k in keys}
    require(all(type(x) in (int, float) and isfinite(x) for x in rows), "invalid value")
    if key.startswith("nonpositive"):
        require(all(type(x) is int and x >= 0 for x in rows), "negative count")
        return sum(rows)
    if key == "query_min":
        return min(rows)
    require(min(rows) >= 0, "negative magnitude")
    return max(rows)


def passed(row):
    return (
        row["nonpositive_features"] == 0
        and row["nonpositive_queries"] == 0
        and row["query_min"] > 0
        and row["mass_max_rel"] < 5e-6
        and row["kv_grad_l2"] < 5e-6
        and row["mixed_max_abs"] < 1e-6
    )


def stress_summary(report):
    raw = (HERE.parent / "positive_online/numerical.json").read_bytes()
    require(report["source"] == ORACLE == sha256(raw).hexdigest(), "source mismatch")
    ref = json.loads(raw)
    require(
        report["device"] == "cpu"
        and report["final_read_only"] is True
        and report["hardware_qualified"] is False
        and report["inputs"] == 47
        and report["candidate_final_reads"] == 188
        and report["query_vectors_per_final_read"] == 160
        and report["torch"] == ref["torch"],
        "stress protocol",
    )
    metrics = []
    for row, orig in zip(report["cases"], ref["cases"], strict=True):
        require(all(row[t] == orig[t] for t in ("case", "seeds", "policy")), "stress group")
        m = {key: row[key] for key in (*CUTS, "old_over_retained_mass")}
        metrics.append(m)
        active = {"k", "v"}
        if row["policy"] in ("gated", "forget"):
            active.add("forget")
        if row["policy"] in ("gated", "write"):
            active.add("write")
        for c in CUTS:
            require(set(m[c]) == set(MODES), "missing precision method")
            for d in m[c].values():
                for key in ("state_grad_l2", "state_grad_max_abs"):
                    require(set(d[key]) == active, "missing active coefficient")
                for key in ("mixed_grad_l2_by_input", "mixed_grad_max_abs"):
                    require(set(d[key]) == active | {"q"}, "mixed inventory")
                require(
                    set(d["omitted_state_grad_max_abs"]) == active - {"forget"},
                    "excluded derivative",
                )
                require((d["nonpositive_queries"] == 0) == (d["query_min"] > 0), "mass sign")
        require(
            m["old_over_retained_mass"]["feature"] >= 1
            and m["old_over_retained_mass"]["query"] >= 1,
            "retained mass exceeds prior mass",
        )
    require(sum(len(row["seeds"]) for row in report["cases"]) == 47, "incomplete census")
    extrema = reduction(metrics)
    require(extrema == report["extrema"], "incorrect maxima")
    result = {}
    for c in CUTS:
        result[c] = {}
        for mode in MODES:
            row = extrema[c][mode]
            failures = [[r["case"], r["policy"]] for r in report["cases"] if not passed(r[c][mode])]
            require(passed(row) == (not failures), "changed acceptance")
            result[c][mode] = dict(
                failed_groups=failures,
                query_error=row["mass_max_rel"],
                feature_error=row["feature_mass_max_rel"],
                kv_error=row["kv_grad_l2"],
                read_error=row["mixed_max_abs"],
                mixed_gradient=row["mixed_grad_l2"],
                state_gradient=max(row["state_grad_l2"].values()),
                excluded=max(row["omitted_state_grad_max_abs"].values()),
            )
    return result


def verify():
    scalar = read("scalar.json")
    require(scalar == json.loads(json.dumps(audit(), allow_nan=False)), "scalar replay changed")
    report = read("stress.json")
    a, b = read("timing-a.json"), read("timing-b.json")
    require(report["torch"] == a["torch"] == b["torch"], "changed numerical environment")
    return dict(stress=stress_summary(report), scalar=scalar["summary"], timing=compare_pair(a, b))


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, indent=2, allow_nan=False))
