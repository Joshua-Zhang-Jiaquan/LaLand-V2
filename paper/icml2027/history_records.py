"""Rebuild the matched history appendix from the two public development aggregates."""

from hashlib import sha256
import json
from math import fsum, isclose, isfinite
import re

from cycle_four_records import BASE, ROOT, need

TEX = ROOT / "results/history.tex"
TEMPLATE = ROOT / "history_template.tex"
PRIMARY = "history_profile/result.json"
PROFILE = "history_profile/profile.json"
SOURCES = {
    PRIMARY: "647c012e6f6ca1268935c1d136cbe5dd331f8b9eba857a50141176dde17c142c",
    PROFILE: "a2aa668808954f494c0938ef07e54d978e70594a4ace838bfa06d8c882d3e95f",
}
SHARED = set()
# The shifted comparison commits to the accepted labels and original F2 aggregate.
TARGETS = "b3f2dfcceaaa136553b8755f9e5b7d0d74e98ad469f3908dede69779f44db772"
ARCHIVE = "447430f49da93e6ee2c89a51e8e0ffaf3ef6b0166e81335f913ad5c580748be3"
MODELS = ("F1", "F2")
DOMAINS = ("English", "Chinese", "math", "QA")
VIEWS = tuple((m, w) for m in MODELS for w in (4, 16))
PATHS = ("N4", "N16", "R4", "R16", "C4_4", "C4_16", "C16_4", "C16_16")
CONTRASTS = (("C4_4", "C4_16"), ("C16_4", "C16_16"), ("C4_16", "C16_16"),
             ("N16", "C4_16"), ("C4_16", "R16"), ("R4", "R16"))
GROUPS = ("inside", "boundary", "far", "unseen")
N = 64 * 256


def load():
    data = {}
    for name, pin in SOURCES.items():
        raw = (BASE / name).read_bytes()
        need(sha256(raw).hexdigest() == pin)
        data[name] = json.loads(raw)
    for source, protocol in ((PRIMARY, "width_trial"), (PROFILE, "history_profile")):
        path = protocol + "/DESIGN.md"
        need(sha256((BASE / path).read_bytes()).hexdigest() == data[source]["pins"][path])
    return data


def close(x, y):
    need(isfinite(x) and isfinite(y) and isclose(x, y, abs_tol=2e-12, rel_tol=0))


def pooled(row):
    need(set(row["domains"]) == set(DOMAINS))
    close(row["mean"], fsum(row["domains"].values()) / 4)


def difference(e, left, right):
    pooled(e)
    close(e["mean"], left["mean"] - right["mean"])
    for d in DOMAINS:
        close(e["domains"][d], left["domains"][d] - right["domains"][d])


def family(x, size, interactions):
    need((x["documents"], x["targets"], x["draws"], x["seed"]) == (64, N, 20000, 177313))
    need(len(x["effects"]) == size and len(x["interactions"]) == interactions)
    need(0 < x["critical"] < float("inf"))
    for row in x["losses"]:
        pooled(row)
        need(min(row["domains"].values()) >= 0)
    for e in x["effects"] + x["interactions"]:
        lo, hi = e["pointwise"]
        need(isfinite(lo) and isfinite(hi) and lo <= hi and e["descriptive"] is False
             and 0 < e["sd"] < float("inf"))
    for e in x["effects"]:
        half = x["critical"] * e["sd"]
        lo, hi = e["simultaneous"]
        close(lo, e["mean"] - half)
        close(hi, e["mean"] + half)


def histories(x):
    family(x, 12, 4)
    levels = x["losses"]
    need([(r["model"], r["path"]) for r in levels] == [(m, k) for m in MODELS for k in PATHS])
    scores = {(r["model"], r["path"]): r for r in levels}
    comparisons = [(m, a, b) for m in MODELS for a, b in CONTRASTS]
    for e, (m, a, b) in zip(x["effects"], comparisons, strict=True):
        need((e["model"], e["left"], e["right"]) == (m, a, b))
        difference(e, scores[m, a], scores[m, b])

    for e, (a, b) in zip(x["interactions"], (("N4", "R4"), ("N16", "R16"),
                                             ("N4", "C4_4"), ("N16", "C16_16")), strict=True):
        need((e["native"], e["path"]) == (a, b) and "simultaneous" not in e)
        pooled(e)
        for d in DOMAINS:
            first, second = (scores[m, a]["domains"][d] - scores[m, b]["domains"][d]
                             for m in MODELS)
            close(e["domains"][d], second - first)
    bands = [e["simultaneous"] for e in x["effects"]]
    checks = dict(F1_longer_lookup=min(bands[0][0], bands[1][0]) > 0,
                  F2_longer_lookup=min(bands[6][0], bands[7][0]) > 0,
                  F2_useful_cost=bands[9][0] > 0 and bands[8][1] < .01)
    need(set(x["checks"]) == set(checks) and all(x["checks"][k] is v for k, v in checks.items()))
    need(all(checks.values()))
    need(bands[8][0] < 0 < bands[8][1] and min(bands[i][0] for i in (4, 5, 10, 11)) > 0)
    return scores


def opportunities(x, scores):
    family(x, 8, 0)
    keys = [(m, w, k) for m, w in VIEWS for k in ("original", "counts", "expected")]
    need([(r["model"], r["width"], r["reader"]) for r in x["losses"]] == keys)
    levels = dict(zip(keys, x["losses"], strict=True))
    pairs = [(m, w, a, "expected") for m, w in VIEWS for a in ("original", "counts")]
    for e, (m, w, a, b) in zip(x["effects"], pairs, strict=True):
        need((e["model"], e["width"], e["left"], e["right"]) == (m, w, a, b))
        left, right = levels[m, w, a], levels[m, w, b]
        difference(e, left, right)
        for r in (left, right):
            need(0 <= r["hit_rate"] <= 1 and r["hit_rate"] * N == round(r["hit_rate"] * N))
        fixed, broken = e["corrections"], e["regressions"]
        need(type(fixed) is type(broken) is int and min(fixed, broken) >= 0 and fixed + broken <= N)
        close(e["hit_pp"], 100 * (right["hit_rate"] - left["hit_rate"]))
        close(e["hit_pp"], 100 * (fixed - broken) / N)
        if a == "original":
            calibrated = scores[m, f"C{w}_{w}"]
            close(left["mean"], calibrated["mean"])
            for d in DOMAINS:
                close(left["domains"][d], calibrated["domains"][d])
    last = x["effects"][-2:]
    positive = all(e["simultaneous"][0] > 0 for e in last)
    practical = positive and min(e["mean"] for e in last) >= .001
    need(x["checks"]["F2_16K_offer_support"] is positive
         and x["checks"]["F2_16K_practical"] is practical)
    need(all(e["simultaneous"][0] < 0 < e["simultaneous"][1] for e in last))
    return last


def partition(row, size, greedy):
    groups = row["groups"]
    need(row["targets"] == size and set(groups) == set(GROUPS))
    need(sum(g["targets"] for g in groups.values()) == size)
    for g in groups.values():
        n = g["targets"]
        need(type(n) is int and 0 <= n <= size and (g["gain"] is None) == (n == 0))
        close(g["contribution"], (g["gain"] or 0.) * n / size)
    close(row["contribution"], row["gain"])
    close(fsum(g["contribution"] for g in groups.values()), row["gain"])
    for r in (row, *groups.values()):
        a, b = r["better"], r["worse"]
        if greedy:
            need(type(a) is type(b) is int and min(a, b) >= 0 and a + b <= r["targets"])
        else:
            need(a is b is None)
    if greedy:
        for k in ("better", "worse"):
            need(row[k] == sum(g[k] for g in groups.values()))


def profile(p, scores, originals):
    need((p["documents"], p["targets"], len(p["effects"])) == (64, N, 12))
    codes = {"native": "N{}", "contextual": "R{}", "context_alternative": "A{}",
             "calibrated": "C{0}_{0}", "lookup4": "C16_4"}
    readers = {*codes, "edit", "complete", "shared", "cache"}
    expected = {(m, w, k) for m, w in VIEWS for k in readers if w == 16 or k != "lookup4"}
    need(len(p["levels"]) == len(expected) and
         {(r["model"], r["width"], r["reader"]) for r in p["levels"]} == expected)
    levels = dict(scores)
    for r in p["levels"]:
        m, w, k = r["model"], r["width"], r["reader"]
        pooled(r)
        need((m, w) in VIEWS and set(r["by_domain"]) == set(DOMAINS)
             and all(type(n) is int and 0 <= n <= N // 4 for n in r["by_domain"].values())
             and sum(r["by_domain"].values()) == r["correct"])
        if k == "calibrated":
            close(r["correct"] / N, originals[m, w])
        if k not in codes:
            continue
        key = (m, codes[k].format(w))
        if key in scores:
            for d in DOMAINS:
                close(r["domains"][d], scores[key]["domains"][d])
        levels[key] = r

    pairs = (("N4", "N16"), ("R4", "R16"), ("A4", "A16"), *CONTRASTS[:3])
    common = {}
    for e, (m, a, b) in zip(p["effects"], ((m, *ab) for m in MODELS for ab in pairs), strict=True):
        need((e["model"], e["left"], e["right"]) == (m, a, b) and set(e["domains"]) == set(DOMAINS))
        left, right = levels[m, a], levels[m, b]
        greedy = "C4_16" not in (a, b)
        for d in (None, *DOMAINS):
            r = e if d is None else e["domains"][d]
            partition(r, N if d is None else N // 4, greedy)
            counts = tuple(r["groups"][k]["targets"] for k in GROUPS)
            need(common.setdefault(d, counts) == counts)
            close(r["gain"], (left["mean"] - right["mean"] if d is None else
                              left["domains"][d] - right["domains"][d]))
            if greedy:
                delta = (right["correct"] - left["correct"] if d is None else
                         right["by_domain"][d] - left["by_domain"][d])
                need(r["better"] - r["worse"] == delta)
        for k, g in e["groups"].items():
            parts = [r["groups"][k] for r in e["domains"].values()]
            close(g["contribution"], fsum(z["contribution"] for z in parts) / 4)
            for field in (("targets", "better", "worse") if greedy else ("targets",)):
                need(g[field] == sum(z[field] for z in parts))
    groups = p["effects"][7]["groups"]
    need(groups["far"]["contribution"] > 0 > groups["unseen"]["contribution"])
    return groups


def validate(data):
    need(set(data) == set(SOURCES))
    main, extra = data[PRIMARY], data[PROFILE]
    need((main["model_step"], main["positions"], main["seed"], main["split"]) ==
         (11778, 10**10, 42, "development"))
    need(main["linked_targets"] == TARGETS and main["archive"] == ARCHIVE)
    for k in ("linked_targets", "panel_digest", "receipt_hashes"):
        need(main[k] == extra[k])
    receipts = main["receipt_hashes"]
    need(set(receipts) == {f"{m}-{w}" for m, w in VIEWS} and len(set(receipts.values())) == 4)
    need(all(re.fullmatch("[0-9a-f]{64}", v) for v in
             (main["panel_digest"], main["linked_targets"], *receipts.values())))
    h = main["histories"]
    scores = histories(h)
    offers = opportunities(main["offers"], scores)
    originals = {(r["model"], r["width"]): r["hit_rate"] for r in main["offers"]["losses"]
                 if r["reader"] == "original"}
    groups = profile(extra["profile"], scores, originals)
    return h["effects"], scores, offers, groups


def band(e):
    lo, hi = e["simultaneous"]
    return rf"\({e['mean']:+.6f}\)", rf"\([{lo:+.6f},{hi:+.6f}]\)"


def notation(path):
    return path[0] + "(" + path[1:].replace("_", ",") + ")"


def render(data):
    effects, scores, offers, groups = validate(data)
    rows = []
    for i, (a, b) in enumerate(CONTRASTS):
        label = rf"\({notation(a)}-{notation(b)}\)"
        cells = [label, *band(effects[i]), *band(effects[i + len(CONTRASTS)])]
        rows.append(" & ".join(cells) + r" \\")

    def loss(path):
        return f"{scores['F2', path]['mean']:.6f}"

    fields = dict(ROWS="\n".join(rows), SHORT=loss("C4_16"), FULL=loss("C16_16"),
                  UPPER=f"{effects[8]['simultaneous'][1]:.6f}", GAP=f"{effects[10]['mean']:.6f}",
                  FROM=loss("R4"), TO=loss("R16"), TOTAL=f"{N:,}",
                  ORIGINAL=" ".join(band(offers[0])), COUNTS=" ".join(band(offers[1])))
    for key in GROUPS:
        g = groups[key]
        fields[key.upper()] = f"{g['contribution']:+.6f}"
        if key != "inside":
            fields[key.upper() + "_N"] = f"{g['targets']:,}"
    text = TEMPLATE.read_text()
    for key, value in fields.items():
        marker = f"@@{key}@@"
        need(text.count(marker) == 1)
        text = text.replace(marker, value)
    need("@@" not in text)
    return text


def verify():
    need(TEX.read_bytes() == render(load()).encode())


if __name__ == "__main__":
    print(render(load()), end="")
