"""Cross-check aggregate families, archived reference, and supplemental accounting."""

from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import re

from context_trial.report import check as earlier_check, PIN
from . import VIEWS, MODELS, METHODS, GROUPS, PAIRS, WIDTH, N, _DOMAINS, _check, memory


def close(a, b):
    _check(isclose(a, b, rel_tol=0., abs_tol=3.e-11), "inconsistent aggregate")


def signed(record, positive=True):
    return not record["descriptive"] and (record["simultaneous"][0] > 0. if positive
                                          else record["simultaneous"][1] < .01)


def pooled(row):
    _check(set(row["domains"]) == set(_DOMAINS), "incomplete domain set")
    close(row["mean"], fsum(row["domains"].values())/4)


def bands(report, count, interactions):
    _check((report["documents"], report["targets"], report["seed"], report["draws"],
            len(report["effects"]), len(report["interactions"])) ==
           (64, 64*N, 177313, 20000, count, interactions), "wrong family")
    critical = report["critical"]
    for x in report["effects"] + report["interactions"]:
        pooled(x)
        a, b = x["pointwise"]
        _check(isfinite(a) and isfinite(b) and a <= b and x["sd"] >= 0.
               and isfinite(x["sd"]), "invalid uncertainty")
        if x["descriptive"]:
            _check(x["sd"] == 0., "fixed contrast with variation")
        if "simultaneous" in x:
            margin = 0. if x["descriptive"] else critical * x["sd"]
            _check(margin >= 0., "invalid interval")
            for value, expected in zip(x["simultaneous"], [x["mean"]-margin, x["mean"]+margin],
                                       strict=True):
                close(value, expected)


def families(history, offers):
    bands(history, 12, 4)
    bands(offers, 8, 0)
    keys = ("N4", "N16", "R4", "R16", "C4_4", "C4_16", "C16_4", "C16_16")
    h = {(r["model"], r["path"]): r for r in history["losses"]}
    _check(list(h) == [(m, k) for m in MODELS for k in keys] and len(history["losses"]) == 16,
           "missing path")
    labels = (("C4_4", "C4_16"), ("C16_4", "C16_16"), ("C4_16", "C16_16"),
              ("N16", "C4_16"), ("C4_16", "R16"), ("R4", "R16"))
    for r in h.values():
        pooled(r)
    for i, e in enumerate(history["effects"]):
        m = MODELS[i//6]
        a, b = labels[i%6]
        _check((e["model"], e["left"], e["right"]) == (m, a, b), "wrong contrast")
        for d in _DOMAINS:
            close(e["domains"][d], h[m, a]["domains"][d] - h[m, b]["domains"][d])
    between = (("N4", "R4"), ("N16", "R16"), ("N4", "C4_4"), ("N16", "C16_16"))
    for e, (a, b) in zip(history["interactions"], between, strict=True):
        _check((e["native"], e["path"]) == (a, b) and "simultaneous" not in e,
               "wrong interaction")
        for d in _DOMAINS:
            x = [h[m, a]["domains"][d]-h[m, b]["domains"][d] for m in MODELS]
            close(e["domains"][d], x[1]-x[0])
    e = history["effects"]
    _check(history["checks"] == dict(F1_longer_lookup=signed(e[0]) and signed(e[1]),
                                     F2_longer_lookup=signed(e[6]) and signed(e[7]),
                                     F2_useful_cost=signed(e[9]) and signed(e[8], False)),
           "wrong history check")
    o = {(r["model"], r["width"], r["reader"]): r for r in offers["losses"]}
    _check(list(o) == [(m, w, k) for m, w in VIEWS for k in ("original", "counts", "expected")]
           and len(offers["losses"]) == 12, "missing offer control")
    for r in o.values():
        pooled(r)
        _check(0 <= r["hit_rate"] <= 1., "invalid accuracy")
        close(r["hit_rate"] * 16384, round(r["hit_rate"] * 16384))
    for i, e in enumerate(offers["effects"]):
        m, w = VIEWS[i//2]
        a = ("original", "counts")[i%2]
        _check((m, w, a, "expected") == (e["model"], e["width"], e["left"], e["right"]),
               "wrong offer contrast")
        l, r = o[m, w, a], o[m, w, "expected"]
        close(o[m, w, "original"]["mean"], h[m, f"C{w}_{w}"]["mean"])
        close(e["hit_pp"], 100.*(r["hit_rate"]-l["hit_rate"]))
        close(e["hit_pp"], 100.*(e["corrections"]-e["regressions"])/16384)
        for d in _DOMAINS:
            close(e["domains"][d], l["domains"][d] - r["domains"][d])
    _check(len(offers["counts"]) == len(VIEWS), "incomplete counts")
    for x, (m, w) in zip(offers["counts"], VIEWS, strict=True):
        _check((x["model"], x["width"]) == (m, w)
               and x["exact"]+x["short"]+x["empty"] == 16384
               and 0 <= x["eligible"] <= x["multi"] <= 16384-x["empty"], "incorrect counts")
    last = offers["effects"][-2:]
    passed = all(map(signed, last))
    _check(offers["checks"] == dict(F2_16K_offer_support=passed, F2_16K_practical=passed and
                                    min(x["mean"] for x in last) >= .001), "wrong offers decision")
    return h, o


def source():
    buf = (Path(__file__).resolve().parent.parent / "context_trial" / "result.json").read_bytes()
    _check(sha256(buf).hexdigest() == PIN, "earlier reference changed")
    value = json.loads(buf)
    earlier_check(value)
    return value


def _partition(x, n):
    _check(x["targets"] == n and set(x["groups"]) == set(GROUPS), "incorrect subgroup inputs")
    close(x["contribution"], x["gain"])
    parts = list(x["groups"].values())
    _check(all(p["targets"] >= 0 for p in parts) and sum(p["targets"] for p in parts) == n,
           "incomplete subgroups")
    for part in parts:
        _check((part["targets"] == 0) == (part["gain"] is None), "empty categories")
        close(part["contribution"], (part["gain"] or 0.)*part["targets"]/n)
    close(fsum(p["contribution"] for p in parts), x["gain"])
    for item in (x, *parts):
        b, w = item["better"], item["worse"]
        _check((b is w is None) or
               (type(b) is type(w) is int and b >= 0 and w >= 0 and b+w <= item["targets"]),
               "invalid greedy count")
    for k in ("better", "worse"):
        if x[k] is not None:
            _check(all(type(p[k]) is int for p in parts), "missing group count")
            _check(sum(p[k] for p in parts) == x[k] and 0 <= x[k] <= n, "invalid hit change")
        else:
            _check(all(p[k] is None for p in parts), "missing greedy scores")


def reconcile(main, extra):
    ref = source()
    _check((main["model_step"], main["positions"], main["seed"], main["split"]) ==
           (11778, 10**10, 42, "development"), "wrong checkpoint")
    _check(main["archive"] == ref["archive"] and main["linked_targets"] == ref["target_hash"]
           and main["receipt_hashes"]["F2-16"] == ref["score_receipts"], "reference changed")
    _check(set(main["receipt_hashes"]) == {f"{m}-{w}" for m, w in VIEWS}, "missing receipts")
    for k in ("panel_digest", "linked_targets", "receipt_hashes"):
        _check(main[k] == extra[k], "mismatched input")
    for digest in (main["panel_digest"], *main["receipt_hashes"].values()):
        _check(re.fullmatch("[0-9a-f]{64}", digest), "wrong digest")
    h, o = families(main["histories"], main["offers"])
    r = extra["profile"]
    _check((r["documents"], r["targets"], len(r["effects"])) == (64, 16384, 12),
           "incorrect profile dimensions")
    labels = {(m, w, k) for m, w in VIEWS for k in METHODS}
    labels |= {(m, 16, "lookup4") for m in MODELS}
    levels = {(x["model"], x["width"], x["reader"]): x for x in r["levels"]}
    _check(set(levels) == labels and len(levels) == len(r["levels"]), "missing reference")
    scores = dict(h)
    for (m, w, k), x in levels.items():
        pooled(x)
        _check(set(x["by_domain"]) == set(_DOMAINS) and sum(x["by_domain"].values()) == x["correct"]
               and all(0 <= q <= 4096 for q in x["by_domain"].values()), "incorrect hit total")
        if m == "F2" and w == 16 and k in METHODS:
            close(x["mean"], ref["results"]["nll"][k])
            close(x["correct"]/16384, ref["results"]["accuracy"][k])
        if k == "calibrated":
            close(x["correct"]/16384, o[m, w, "original"]["hit_rate"])
        key = {"native": f"N{w}", "contextual": f"R{w}", "context_alternative": f"A{w}",
               "lookup4": "C16_4", "calibrated": f"C{w}_{w}"}.get(k)
        if key is not None:
            if (m, key) in scores:
                close(x["mean"], scores[m, key]["mean"])
                for d in _DOMAINS:
                    close(x["domains"][d], scores[m, key]["domains"][d])
            scores[m, key] = x
    common = None
    common_domain = None
    for i, e in enumerate(r["effects"]):
        m = MODELS[i//6]
        a, b, label = PAIRS[i%6]
        _check((e["model"], e["name"], e["left"], e["right"]) == (m, label, a, b),
               "wrong supplemental contrast")
        _partition(e, 16384)
        here = {k: e["groups"][k]["targets"] for k in GROUPS}
        common = common or here
        _check(common == here, "history categories changed")
        x, y = scores[m, a], scores[m, b]
        close(e["gain"], x["mean"]-y["mean"])
        _check(set(e["domains"]) == set(_DOMAINS), "wrong domain set")
        per_domain = {}
        for d in _DOMAINS:
            sub = e["domains"][d]
            _partition(sub, 4096)
            close(sub["gain"], x["domains"][d]-y["domains"][d])
            per_domain[d] = tuple(sub["groups"][k]["targets"] for k in GROUPS)
            if "C4_16" in (a, b):
                _check(sub["better"] is sub["worse"] is None, "unexpected domain counts")
            else:
                _check(type(sub["better"]) is int and type(sub["worse"]) is int and
                       sub["better"] - sub["worse"] == y["by_domain"][d] - x["by_domain"][d],
                       "incorrect domain hit change")
        common_domain = common_domain or per_domain
        _check(common_domain == per_domain, "mismatched domain groups")
        for k in GROUPS:
            for field in ("targets", "better", "worse"):
                value = e["groups"][k][field]
                if value is not None:
                    _check(sum(q["groups"][k][field] for q in e["domains"].values()) == value,
                           "incorrect pooled count")
            close(e["groups"][k]["contribution"],
                  fsum(v["groups"][k]["contribution"] for v in e["domains"].values())/4)
        if "C4_16" in (a, b):
            _check(e["better"] is e["worse"] is None, "unexpected greedy estimate")
        else:
            _check(type(e["better"]) is int and type(e["worse"]) is int, "missing greedy counts")
            close(e["better"] - e["worse"], y["correct"] - x["correct"])
    for row, (m, w) in zip(extra["offline"], VIEWS, strict=True):
        _check((m, w, row["arrays"]) == (row["model"], row["width"], memory(w)), "wrong view")
        if (m, w) == ("F2", 16):
            _check(row["clocks"] == ref["offline"], "changed F2 costs")
        clocks = {"native_with_features_wall", "external_all_25_cpu", "external_all_25_wall",
                  "calibrated_cpu", "calibrated_wall"}
        if (m, w) != ("F2", 16):
            clocks.add("native_with_features_cpu")
        if w == 16:
            clocks.update(("lookup4_cpu", "lookup4_wall"))
        _check(set(row["clocks"]) == clocks, "incorrect clock set")
        for value in row["clocks"].values():
            lo, hi = value["minimum_seconds"], value["maximum_seconds"]
            _check(0 < lo <= value["median_seconds"] <= hi < float("inf")
                   and lo <= value["total_seconds"]/64 <= hi, "bad clock range")
    reproduction = extra["independent"]
    by_view = reproduction["by_view"]
    _check(set(by_view) == {f"{m}-{w}-{n}" for m, w in VIEWS for n in (4, 16)}
           and all(0. <= v <= 2.e-11 for v in by_view.values())
           and max(by_view.values()) == reproduction["maximum"], "wrong reference comparisons")
    _check(reproduction["targets"] == 8*16384 and 0. <= reproduction["maximum"] <= 2.e-11,
           "incorrect calibration replay")
    return common
