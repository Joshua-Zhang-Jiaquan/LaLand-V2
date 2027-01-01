"""Reconcile aggregate one-query scores, fixed-weight corrections and model identities."""

import argparse
from math import fsum, isclose, isfinite

import endpoint_correction as other
from endpoint_correction.stats import DOMAINS

from . import (AUDIT, CASES, DESIGN, HERE, PAIRS, STEP, WIDTHS, boundary,
               fetch, need, valid)

HEADS = {"native": ("", "total"), "no_pointer": ("_no_pointer", "no_pointer")}
PATHS = ("one", "live", "off")
SUB = {"trained": ("one", "live"), "same_reads": ("one", "off"), "immediate": ("off", "live")}


def _number(x):
    need(type(x) is float and isfinite(x), "invalid estimate")
    return x


def _same(x, y):
    need(isclose(_number(x), _number(y), rel_tol=1e-11, abs_tol=1e-11),
         "inconsistent paired estimate")


def _value(row, k):
    need(set(row["by_domain"]) == set(DOMAINS), "different domains")
    return _number(row["mean"] if k == "all" else row["by_domain"][k])


def _check_estimates(data, prior):
    need(data["documents"] == 256 and set(data["heads"]) == set(HEADS), "wrong panel")
    for name, (suffix, effect) in HEADS.items():
        by_width = data["heads"][name]
        need(set(by_width) == {"short", "long", "gain"}, "missing width")
        for span, estimates in by_width.items():
            levels, deltas = estimates["levels"], estimates["contrasts"]
            need(set(levels) == set(PATHS) and set(deltas) == set(SUB), "missing condition")
            for row in (*levels.values(), *deltas.values()):
                _same(_value(row, "all"), fsum(_value(row, d) for d in DOMAINS) / 4)
            for label, row in deltas.items():
                lo, hi = row["ci95"]
                need(_number(lo) <= _number(hi), "reversed interval")
                if label == "immediate":
                    ref = prior["gains"]["change" if span == "gain" else span][effect]
                    for a, b in zip(row["ci95"], ref["ci95"], strict=True):
                        _same(a, b)
            for domain in ("all", *DOMAINS):
                v = {k: _value(row, domain) for k, row in levels.items()}
                if span != "gain":
                    reported = prior["losses"][span]
                    need(min(v.values()) > 0, "nonpositive loss")
                    for key, reference in (("live", "live"), ("off", "neither")):
                        _same(v[key], _value(reported[reference + suffix], domain))
                else:
                    for key in PATHS:
                        short, long = (_value(by_width[k]["levels"][key], domain) for k in WIDTHS)
                        _same(v[key], short - long)
                for k, (first, second) in SUB.items():
                    sign = -1 if span == "gain" else 1
                    _same(_value(deltas[k], domain), sign * (v[first] - v[second]))
    decision = data["primary"]
    retained, cost = decision["retained_percent"], decision["degradation_percent"]
    for domain in ("all", *DOMAINS):
        one, live, off = (_value(data["heads"]["native"]["long"]["levels"][k], domain)
                          for k in PATHS)
        _same(_value(retained, domain), 100 * (one - off) / one)
        _same(_value(cost, domain), 100 * (off - live) / live)
    low, high = _number(retained["lower95"]), _number(cost["upper95"])
    need(decision["passes"] is (low > 0 and high < .10), "wrong paired decision")


def _partner(arm, header, previously):
    other_header = previously["header"]
    need(other_header["arm"] == PAIRS[arm]
         and other_header["checkpoint"] != header["checkpoint"]
         and other_header["boundary"] != header["boundary"],
         "wrong partner or repeated training endpoint")


def verify(d, arm, pin):
    h = d["header"]
    need(arm in PAIRS and h["arm"] == arm and PAIRS[arm] == d["other_arm"]
         and h["torch"] == d["other_header"]["torch"]
         and d["other_aggregate"] == pin
         and d["version"] == "one-read-at-10b-v1" and d["split"] == "development"
         and d["exploratory"] is True and h["cases"] == CASES
         and h["design"] == DESIGN and h["seed"] == 42 and h["step"] == STEP
         and h["precision"] == "cpu-bf16" and valid(h["implementation"])
         and valid(d["receipt"]) and d["native_audits"] == len(AUDIT)*len(WIDTHS)
         and d["conversion_checks"] == 2*d["native_audits"], "invalid one-read report")
    ref = boundary(arm, h["boundary"])
    need(h["checkpoint"] == ref["checkpoint"] and h["source"] == ref["sidecars"]["development"],
         "wrong single-reader endpoint")
    previously = other.validate(fetch(other.HERE / "evidence" / (PAIRS[arm]+".json"), pin))
    _partner(arm, h, previously)
    need(d["other_header"] == previously["header"] and d["other_receipt"] == previously["receipt"],
         "different two-read archive")
    _check_estimates(d["estimates"], previously["summary"])
    _same(d["drift"]["long"]["training_report"], ref["development_nll"])
    for k in WIDTHS:
        delta = d["drift"][k]
        need(_number(delta["max_abs"]) >= _number(delta["mean_abs"])
             >= abs(_number(delta["cpu_minus_report"])) - 1e-12, "invalid backend difference")
        one = d["estimates"]["heads"]["native"][k]["levels"]["one"]
        _same(one["mean"], _number(delta["training_report"]) + delta["cpu_minus_report"])
    return d["estimates"]


def table(arm, aggregate, prior):
    single = fetch(HERE / "evidence" / (arm + ".json"), aggregate)
    values = verify(single, arm, prior)
    decision = values["primary"]
    primary = arm == "F1"
    a, b = decision["retained_percent"], decision["degradation_percent"]
    out = [
        f"## {arm} and {PAIRS[arm]} · " + ("primary" if primary else "descriptive"),
        "", "Positive loss differences favor using the reader on the right. "
        "Extra gain compares the long and short differences. All losses are nats per target.",
        "", "| Copy | Input | One | Live | Off | One − Live | One − Off | Off − Live |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for h in HEADS:
        for w, caption in (("short", "4K"), ("long", "16K"), ("gain", "Extra gain")):
            record = values["heads"][h][w]
            row = ["On" if h == "native" else "Off", caption]
            for key in PATHS:
                row.append(f"{record['levels'][key]['mean']:.6f}" if w != "gain" else "—")
            for key in SUB:
                x = record["contrasts"][key]
                lo, hi = x["ci95"]
                row.append(f"{x['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
            out.append("| " + " | ".join(row) + " |")
    out.extend([
        "", f"With a single read in each model, the 16K reduction was {a['mean']:+.4f}% "
        f"(lower bound {a['lower95']:+.4f}%). Removing the correction changed loss by "
        f"{b['mean']:+.4f}% (upper bound {b['upper95']:+.4f}%).",
    ])
    if primary:
        out.append("Both exploratory conditions passed." if decision["passes"]
                   else "At least one exploratory condition failed.")
    offsets = []
    for width, label in (("short", "4K"), ("long", "16K")):
        delta = single["drift"][width]
        offsets.append(f"{label} mean {delta['cpu_minus_report']:+.7f}, "
                       f"largest absolute difference {delta['max_abs']:.7f}")
    out.extend(["", f"Native {arm} CPU minus training GPU loss in nats per target. "
                + ". ".join(offsets) + "."])
    return "\n".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--flat", nargs=2, required=True)
    p.add_argument("--hierarchy", nargs=2)
    args = p.parse_args()
    print("# One query at inference after training with one or two\n")
    print("[Protocol and definitions](DESIGN.md) · [Intervention](../endpoint_correction/README.md)\n")
    print(table("F1", *args.flat))
    if args.hierarchy:
        print()
        print(table("H1", *args.hierarchy))
