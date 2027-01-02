"""Check the released aggregate against both earlier F2 tables and all three policy families."""

from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import re

from history_profile import GROUPS
from history_profile.verify import bands, close, pooled, reconcile
from width_trial import _DOMAINS, _check

from . import PAIRS, PATHS, _checks
from . import cost

ROOT = Path(__file__).resolve().parent
STATES = ("zero", "mid", "one")
MAPPED = dict(N="native", C="calibrated", L="complete", S="shared",
              R="contextual", A="context_alternative")
COUNTS = ("wins", "ties", "losses", "fixed", "broken")


def earlier():
    folder = ROOT.parent / "history_profile"
    main, profile = [json.loads((folder/f"{k}.json").read_bytes()) for k in ("result", "profile")]
    reconcile(main, profile)
    levels = {a+str(r["width"]): r for r in profile["profile"]["levels"] if r["model"] == "F2"
              for a, name in MAPPED.items() if name == r["reader"]}
    levels["C4_16"], = [r for r in main["histories"]["losses"]
                        if (r["model"], r["path"]) == ("F2", "C4_16")]
    return main, levels, profile["profile"]["effects"][0]


def _slice(row, delta, hits, docs, reference):
    size = docs*256
    _check(all(type(row[k]) is int and row[k] >= 0 for k in COUNTS)
           and row["wins"]+row["ties"]+row["losses"] == docs, "incomplete win counts")
    _check(row["fixed"]-row["broken"] == hits, "incorrect top-one change")
    parts = row["groups"]
    _check(set(parts) == set(GROUPS), "occurrence breakdown")
    for key, item in parts.items():
        n = item["targets"]
        _check(n == reference["groups"][key]["targets"] and type(n) is int
               and (item["gain"] is None) == (n == 0), "wrong target membership")
        _check(all(type(item[k]) is int and item[k] >= 0 for k in ("fixed", "broken"))
               and item["fixed"]+item["broken"] <= n, "wrong group change")
        close(item["contribution"], (item["gain"] or 0.)*n/size)
    _check(sum(x["targets"] for x in parts.values()) == size, "target accounting")
    close(fsum(x["contribution"] for x in parts.values()), delta)
    for key in ("fixed", "broken"):
        _check(sum(x[key] for x in parts.values()) == row[key], "group hit accounting")


def _check_family(s, levels, reference, verified):
    bands(s, 12, 0)
    _check([(x["left"], x["right"]) for x in s["effects"]] == list(PAIRS), "wrong paired family")
    _check([r["path"] for r in s["losses"]] == list(PATHS), "wrong reader list")
    table = {r["path"]: r for r in s["losses"]}
    for key, r in table.items():
        pooled(r)
        _check(set(r["by_domain"]) == set(_DOMAINS) and r["correct"] == sum(r["by_domain"].values())
               and all(type(x) is int and 0 <= x <= 4096 for x in r["by_domain"].values())
               and all(isfinite(x) and x >= 0 for x in r["domains"].values()), "invalid score")
        if key in levels:
            previous = levels[key]
            close(r["mean"], previous["mean"])
            for d in _DOMAINS:
                close(r["domains"][d], previous["domains"][d])
            if "correct" in previous:
                _check((r["correct"], r["by_domain"]) == (previous["correct"], previous["by_domain"]),
                       "changed reference predictions")
    for e in s["effects"]:
        left, right = table[e["left"]], table[e["right"]]
        close(e["mean"], left["mean"]-right["mean"])
        _slice(e, e["mean"], right["correct"]-left["correct"], 64, reference)
        parts = e["by_domain"]
        _check(set(parts) == set(_DOMAINS), "missing domain")
        for d, part in parts.items():
            close(e["domains"][d], left["domains"][d]-right["domains"][d])
            _slice(part, e["domains"][d], right["by_domain"][d]-left["by_domain"][d],
                   16, reference["domains"][d])
        for k in COUNTS:
            _check(sum(p[k] for p in parts.values()) == e[k], "sum of domain counts")
        for g in GROUPS:
            close(fsum(p["groups"][g]["contribution"] for p in parts.values())/4,
                  e["groups"][g]["contribution"])
            for k in ("fixed", "broken"):
                _check(sum(p["groups"][g][k] for p in parts.values()) == e["groups"][g][k],
                       "sum of group counts over domains")
    _check(s["checks"] == _checks(s["effects"]), "decisions")
    _check(verified["effects"] == 12 and 0 <= verified["maximum"] < 5e-12
           and verified["constant"] == sum(d["descriptive"] for d in s["effects"])
           and abs(verified["critical"]-s["critical"]) < 1e-8, "independent bootstrap discrepancy")
    return table


def _work(w):
    _check((w["documents"], w["targets"]) == (64, 16384) and
           w["memory"] == dict(local=cost._memory(4096), archived=cost._memory(16384)),
           "incorrect cost basis")
    g = w["gates"]
    _check(set(g) == set(cost._GATES) and g["L"] == g["Z"] == g["U"], "changed missing support")
    for k, row in g.items():
        _check(0 <= row["old_words"] <= row["all_words"] and
               0 <= row["old_mass"] <= row["all_mass"] <= 16384.00001, "invalid missing mass")
        for part in ("all_mass", "old_mass"):
            close(row["mean_"+part], row[part]/16384)
        if k in ("A", "P"):
            _check(row["old_words"] == row["old_mass"] == 0, "full key missing")
    _check(set(w["times"]) == set(cost._STAGES), "missing stage")
    for r in w["times"].values():
        for k in ("cpu", "wall"):
            _check(0 < r[k]["median"] <= r[k]["total"] and isfinite(r[k]["total"]), "invalid time")


def check(x):
    main, levels, occurrence = earlier()
    _check((x["mode"], x["model"], x["step"], x["seed"], x["positions"], x["replayed"]) ==
           ("development", "F2", 11778, 42, 10**10, 71), "wrong source")
    _check(all(x[k] == main[k] for k in ("panel_digest", "linked_targets")), "misaligned panel")
    _check(x["source"] == "1b8ba7e38e901de706ecb6e195def900448269bbdb3c4d4db685cbd8920559a5"
           and all(re.fullmatch("[a-f0-9]{64}", x[k]) for k in ("inputs", "bindings")),
           "wrong source digest")
    registered = ["crossed_history/"+k for k in ("DESIGN.md", "MISSING.md", "cost.py",
                  "report.py", "__init__.py")]
    registered += ["history_profile/profile.json", "history_profile/result.json", "width_trial/__init__.py",
                   "semantic_crop/__init__.py", "semantic_crop/gate.py"]
    _check(x["protocols"] == {k: sha256((ROOT.parent/k).read_bytes()).hexdigest() for k in registered},
           "registered source changed")
    c = x["controls"]
    _check(c["pivots"] == [0, 15, 16, 31, 32, 123, 255] and c["checks"] == 91
           and c["distributions"] == 13 and c["older_positions"] == 12288
           and all(c[k] is True for k in ("older_only_identity", "short_aligned", "replay"))
           and all(0 <= c[k] <= 2e-5 for k in ("prefix_loss", "prefix_forecast")), "prefix checks")
    _work(x["work"])
    s = x["outcomes"]
    _check(set(s) == set(x["independent"]) == set(STATES), "sensitivity coverage")
    t = {k: _check_family(s[k], levels, occurrence, x["independent"][k]) for k in STATES}
    for m in ("zero", "one"):
        for name in PATHS:
            if name not in ("RL", "AL"):
                _check(t[m][name] == t["mid"][name], "unchanged path moved")
        for z, y in zip(s["mid"]["effects"], s[m]["effects"], strict=True):
            if not {"RL", "AL"}.intersection((z["left"], z["right"])):
                # Their individual draws stay fixed. The family's max statistic may move.
                _check({k: v for k, v in z.items() if k != "simultaneous"} ==
                       {k: v for k, v in y.items() if k != "simultaneous"}, "fixed effect moved")
    _check(x["stable_decisions"] is all(s[k]["checks"] == s["mid"]["checks"] for k in STATES),
           "sensitivity decision")
    return t


def read():
    return json.loads((ROOT/"result.json").read_bytes())
