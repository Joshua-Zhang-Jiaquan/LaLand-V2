"""Reconcile the case-free archive with its eligibility records, then render it."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
import re

from . import DESIGN, HERE, geometry, require

# Binding of the already authenticated development run without any results.
BIND = "474380f13b93ec3c481c0a452ba5a7cc97acd8e68fe074634143806b31740b9f"
COVERAGE = "54704a1a5316e1926acee2998e79fa137b757efe151f732b710dde34f99a27db"
LABELS = {
    "live_length": "262K minus intact 524K",
    "live_identity": "Exchanged minus intact 524K",
    "off_length": "262K minus intact, pointer off",
    "off_identity": "Exchanged minus intact, pointer off",
    "live_forced_identity": "Exchange at fixed addresses",
    "off_forced_identity": "Exchange at fixed addresses, pointer off",
    "zero": "As above, linear paths disabled",
    "linear": "Difference due to enabling linear paths",
    "live_feedback_short": "One minus two queries, 262K",
    "live_feedback_full": "One minus two queries, 524K",
    "live_feedback_length": "Extra length gain from query two",
    "live_feedback_identity": "Extra exchange contrast from query two",
    "pointer_length": "Extra length gain with pointer",
    "pointer_identity": "Extra exchange contrast with pointer",
}


def read(path, pin):
    require(path.is_file() and not path.is_symlink(), "missing evidence")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "changed measurement")
    return json.loads(raw)


def _check(value):
    require(value, "inconsistent final F2 development measurement")


def _number(value):
    _check(type(value) in (float, int) and isfinite(value))
    return value


def _close(x, y):
    _check(isclose(_number(x), _number(y), abs_tol=2e-12, rel_tol=1e-12))


def _levels(v):
    for prefix in ("live_", "off_"):
        p = {k.removeprefix(prefix): x for k, x in v.items() if k.startswith(prefix)}
        _check(min(p[k] for k in ("short", "full", "donated")) >= 0)
        _close(p["length"], p["short"] - p["full"])
        _close(p["identity"], p["donated"] - p["full"])
        _close(p["forced_identity"], p["identity"] + p["address_donated"] - p["address_original"])
        _close(p["feedback_length"], p["feedback_full"] - p["feedback_short"])
        _close(p["feedback_identity"], p["feedback_full"] - p["feedback_donated"])
    for key in ("length", "identity"):
        _close(v["pointer_"+key], v["live_"+key] - v["off_"+key])
    _close(v["linear"], v["off_forced_identity"] - v["zero"])


def verify(results, comparison):
    r = results
    _check(r["parents"] == 40 and r["pairs"] == 20 and r["targets"] == 10240
           and r["draws"] == 10000 and r["seed"] == 42
           and r["cluster_counts"] == dict(en=10, zh=10) and r["missing"] == ["math", "qa"]
           and not r["singleton_strata"])
    cells = r["effects"]
    total = cells["all"]
    _check(set(cells) == {"all", "first", "later"} and len(total) == 30
           and set(LABELS) <= set(total))
    for panel in cells.values():
        _check(panel.keys() == total.keys())
        for row in panel.values():
            a, b = map(_number, row["ci95"])
            parts = row["by_domain"]
            _check(a <= b and set(parts) == {"en", "zh"})
            _close(row["mean"], (_number(parts["en"]) + _number(parts["zh"])) / 2)
    for language in ("en", "zh", "all"):
        levels = {
            name: {k: v["mean"] if language == "all" else v["by_domain"][language]
                   for k, v in panel.items()} for name, panel in cells.items()
        }
        for v in levels.values():
            _levels(v)
        for key, x in levels["all"].items():
            _close(x, (levels["first"][key] + 31*levels["later"][key]) / 32)

    _check(set(r["routes"]) == {"original", "donated"})
    for route in r["routes"].values():
        _check(set(route) == {"different", "buffer", "exchanged"})
        for group in route.values():
            n, v = group["blocks"], group["means"]
            _check(type(n) is int and 0 <= n <= route["different"]["blocks"] <= 320)
            _check((n == 0) == (v is None))
            if n:
                _check(v.keys() == total.keys())
                _levels(v)
    z = r["zero_control"]
    n, k = z["targets_different"], z["blocks_with_changed_input"]
    _check(type(n) is type(k) is int and 0 <= n <= 10240 and 0 <= k <= 320)
    peak = _number(z["max_abs"])
    _check(peak >= 0 and (peak == 0) == (n == 0))
    exact = n == k == 0
    if n == 0:
        _check(all(p["zero"]["ci95"] == [0., 0.] and p["zero"]["mean"] == 0 for p in cells.values()))
    _check(z["exact"] is exact and r["linear_interpretable"] is exact)
    _check(r["linear_positive"] is (exact and total["linear"]["ci95"][0] > 0))
    _check(r["native_both_positive"] is all(total[x]["ci95"][0] > 0
                                           for x in ("live_length", "live_identity")))
    diff = _number(comparison["cpu_minus_gpu"])
    _check(0 <= abs(diff) <= _number(comparison["max_abs_per_history"]) + 2e-12)
    _close(total["live_full"]["mean"], _number(comparison["reported_gpu_nll"]) + diff)


def load(pin):
    d = read(HERE / "evidence/step-11778.json", pin)
    _check(set(d) == {"binding", "receipt", "ordered", "results", "anchor_comparison"})
    h = d["binding"]
    _check(sha256(json.dumps(h, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == BIND)
    _check(h["schedule"] == geometry() and h["design"] == DESIGN and h["split"] == "development"
           and h["population"] == "constructed" and h["positions"] == 10**10 and h["arm"] == "F2")
    _check(all(re.fullmatch("[0-9a-f]{64}", d[k]) for k in ("ordered", "receipt")))
    _check(h["approval"]["chains"][-1] == "0ccaf1fd3d75901a10467466bf310ebc1f7d284d1becfcd7c7e47eeeeb1d657e")
    for step, boundary in ((11650, "52421238a8b26aaef92d60b05bcb4845a1b5ec27eeacf219faeadd31c4c11f9d"),
                           (11778, "e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623")):
        item = read(HERE.parent / f"boundary_snapshot/evidence/F2-{step}.json", boundary)
        _check(h["approval"]["stages"][str(step)]["boundary"] == boundary
               and item["step"] == step and item["reported_gate"] is True)
        if step == 11778:
            _check(item["checkpoint"] == h["checkpoint"])
    coverage = read(HERE.parent / "donor_65/coverage.json", COVERAGE)
    for lang in ("english", "chinese"):
        _check(coverage["domains"][lang]["opportunities"]["262144"] == 0)
    verify(d["results"], d["anchor_comparison"])
    return d


def render(d):
    r, a = d["results"], d["anchor_comparison"]
    e = r["effects"]
    z, levels = r["zero_control"], e["all"]
    native = ("Both native lower bounds exceeded zero." if r["native_both_positive"] else
              "The two native lower bounds did not both exceed zero.")
    linear = ("The disabled control differed. Linear attribution is unavailable."
              if not r["linear_interpretable"] else
              "The disabled control matched exactly. The controlled linear lower bound "
              + ("exceeded zero." if r["linear_positive"] else "did not exceed zero."))
    lines = [
        "# Does the final F2 reader use the opening beyond 262K?", "",
        "[Registered comparisons](DESIGN.md) · [Reproduction](README.md) · "
        "[Panel coverage](../donor_65/coverage.json)", "",
        f"**{native}** {linear}", "",
        "All three predictions use F2 at 10B positions on a single CPU thread with BF16. "
        "The final 256 target IDs are identical. Every exchanged token has at least "
        "265,984 intervening positions before the first target.", "",
        "| View | Native loss | Pointer disabled |", "|---|---:|---:|",
    ]
    for k, label in (("short", "262K crop"), ("full", "524K intact"), ("donated", "524K exchanged")):
        lines.append(f"| {label} | {levels['live_'+k]['mean']:.6f} | {levels['off_'+k]['mean']:.6f} |")
    lines += [
        "", "Effects in nats per target. Positive native length and exchange contrasts favor "
        "the intact full view. First and later refer to slots of each 32-token block.", "",
        "| Contrast | Mean [95% interval] | English | Chinese | First | Later |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        v = levels[key]
        lo, hi = v["ci95"]
        nums = [v["by_domain"][k] for k in ("en", "zh")] + [e[k][key]["mean"] for k in ("first", "later")]
        lines.append(f"| {label} | {v['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] | "
                     + " | ".join(f"{x:+.6f}" for x in nums) + " |")
    lines += [
        "", "Intervals use 10,000 paired bootstrap draws over ten reciprocal pairs per language. "
        "Both directions stay together. The intervals are pointwise and conditional on one "
        "training seed. No math or QA histories enter this panel.", "",
        "## Routing and precision checks", "",
        "Of 320 scored blocks per view, the following counts track either of the two ordered "
        "historical pages. A block may count in multiple columns.", "",
        "| Full view | In exchanged region | In buffer | Pair differs from crop |",
        "|---|---:|---:|---:|",
    ]
    for k, name in (("original", "Intact"), ("donated", "Exchanged")):
        counts = [str(r["routes"][k][q]["blocks"]) for q in ("exchanged", "buffer", "different")]
        lines.append("| " + name + " | " + " | ".join(counts) + " |")
    lines += [
        "", f"With the pointer and both linear paths off at fixed addresses, {z['targets_different']} "
        f"of 10,240 target losses and {z['blocks_with_changed_input']} of 320 block inputs "
        f"differed under exchange. Maximum absolute loss difference was {z['max_abs']:.7g}.", "",
        f"The intact GPU record averaged {a['reported_gpu_nll']:.7f} nats. "
        f"The CPU minus GPU mean was {a['cpu_minus_gpu']:+.7f}, with maximum absolute "
        f"per-history difference {a['max_abs_per_history']:.7f}. All contrasts use CPU scores.", "",
        "Cropping also resets the state, token positions and counts. Exchanging a prefix at "
        "fixed length better isolates its identity. The backgrounds pack multiple source records. "
        "Neither language has a target with 262,144 prior tokens from its own record. Even a "
        "positive effect could reflect cross-record repetition. This analysis cannot establish "
        "reasoning over a single long document or generalization beyond development data.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    print(render(load(parser.parse_args().sha256)))
