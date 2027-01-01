"""Check a witnessed public aggregate and print Markdown. No lookup, fitting or scoring."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, isclose, log
from pathlib import Path
import re

from pair_access.table import need, keys, count, edges, partition
from pair_probability.table import _finite, _match, _score as prior_score

from .layout import generate

DESIGN = "90d070648434422d09821f42441c98fb2600de2a402b48e79236877ee94dd880"
PARENT = "537c617fbb048aa9b9e805e5bec7b4cef566f001ec65b7a3c7545414a0ab93f8"
OLD = dict(add=32, aligned=16, shifted=16, cross=256)
SCALARS = ("centered", "raw", "within", "pooled", "null")
HEADS = (*SCALARS, *OLD)
CHALLENGES = ("split", "unseen", "distractors")
VIEWS = ("fresh", "common", *CHALLENGES)
PANELS = dict(replica=VIEWS, reused=("640", "1280", "binding", *VIEWS))
NAMES = dict(replica="New", reused="Reused")


def _sources():
    root = Path(__file__).parent
    raw = (root.parent/"pair_probability"/"result.json").read_bytes()
    need(sha256(raw).hexdigest() == PARENT and
         sha256((root/"DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    layouts = [generate(i, "pair-kernel-v1") for i in range(12)]
    return json.loads(raw), {k: sha256(b"".join(bytes.fromhex(x.q.digest())
                             for layout in layouts for x in layout[k])).hexdigest() for k in VIEWS}


def _work(heads, n):
    keys(heads, HEADS)
    for name in OLD:
        w = heads[name]["work"]
        keys(w, ("rows", "visits", "coordinates", "visits_per_row", "coordinates_per_row"))
        c = count(w["coordinates"], n*OLD[name])
        need(c >= n)
        _match(w, dict(rows=n, visits=n*OLD[name], visits_per_row=float(OLD[name]),
                       coordinates_per_row=c/n))
    bins = heads["add"]["work"]["coordinates"]
    active = {}
    for name in SCALARS:
        w = heads[name]["work"]
        keys(w, ("rows", "visits", "bins", "active", "visits_per_row", "bins_per_row"))
        _match(w, dict(rows=n, visits=32*n, visits_per_row=32., bins=bins, bins_per_row=bins/n))
        active[name] = count(w["active"], n)
    # Pooled is the union of rows with nonzero raw or within counts.
    r, w, u = (active[k] for k in ("raw", "within", "pooled"))
    need(max(r, w) <= u <= r+w and 2*u-r-w <= active["centered"] <= u and active["null"] == 0)


def _scalar(r, n, g):
    extra = {"sets", "fixed_question", "fixed_archive", "name_changes"} if g == 12 else set()
    keys(r, extra | {"rows", "groups", "accuracy", "correct", "strict", "near_ties",
                     "nll", "geometric_probability", "complete", "complete_strict", "work"})
    _match(r, dict(rows=n, groups=g))
    c, s, near = (count(r[k], n) for k in ("correct", "strict", "near_ties"))
    need(c-s <= min(n//2, near) and _finite(r["accuracy"]) == c/n)
    partition(c, r["complete"], g, n//g)
    partition(s, r["complete_strict"], g, n//g)
    loss = _finite(r["nll"])
    need(loss >= 0 and loss >= max(n-c, n-s, near)*log(2)/n - 1e-12)
    need(isclose(_finite(r["geometric_probability"]), exp(-loss), rel_tol=1e-15))
    if g == 12:
        edges(r)


def _panel(p, key, previous, inventory):
    n, g = (96, 24) if key in ("640", "1280") else (192, 12)
    keys(p, ("inventory", "rows", "both_pages", "symmetry_checks", "scores", "gains"))
    _match(p, dict(inventory=inventory, rows=n, symmetry_checks=n))
    count(p["both_pages"], n)
    scores = p["scores"]
    _work(scores, n)
    for m in OLD:
        prior_score(scores[m], g == 12)
    if previous:
        need(p["both_pages"] == previous["both_pages"]
             and {m: scores[m] for m in OLD} == previous["scores"])
    for m in SCALARS:
        _scalar(scores[m], n, g)
    for m in ("add", "within", "null"):
        # A complete balanced fitting quartet has equal statistics by label.
        _match(scores[m], dict(strict=0, near_ties=n, correct=n//2, complete=0, complete_strict=0))
        if g == 12:
            need(all(e["changed"] == 0 for e in scores[m]["name_changes"].values()))
    keys(p["gains"], HEADS[1:])
    for m, a in p["gains"].items():
        keys(a, ("mean", "positive", "negative", "tied"))
        x, y, t = (count(a[k], g) for k in ("positive", "negative", "tied"))
        d = _finite(a["mean"])
        need(x+y+t == g and isclose(d, scores[m]["nll"]-scores["centered"]["nll"],
                                    abs_tol=1e-13, rel_tol=1e-13))
        need((y or d >= (x-t)*1e-12/g - 1e-15) and (x or d <= (t-y)*1e-12/g + 1e-15))


def _displacement(d, panels):
    keys(d, ("rows", "matched_additions", "changed_selection", "missing", "unequal_additions",
             "same", "different", "norm_lower", "norm_higher", "norm_same"))
    for v in d.values():
        count(v, 192)
    q = d["matched_additions"]
    need(d["rows"] == q + d["changed_selection"] + d["missing"] + d["unequal_additions"] == 192)
    need(q == d["same"]+d["different"] == d["norm_lower"]+d["norm_higher"]+d["norm_same"])
    need(d["norm_same"] >= d["same"] and d["missing"] == 0)
    a, b = (panels[k]["both_pages"] for k in ("fresh", "distractors"))
    need(abs(a-b) <= d["changed_selection"])
    if a == b == 192 and d["changed_selection"] == 0:
        need(q == 192)


def verify(data):
    keys(data, ("version", "design", "parent", "seed", "generated", "select", "training_credit",
                "primary", "direct", "fitting", "reused", "replica", "decisions", "displacement"))
    _match(data, dict(version="pair-kernel-v1", design=DESIGN, parent=PARENT, seed=42,
                      generated=True, select=False, training_credit=0, primary="replica", direct=3072))
    old, fresh = _sources()
    fit = data["fitting"]
    keys(fit, ("inventory", "rows", "both_pages", "symmetry_checks", "fits", "heads"))
    _match(fit, dict(inventory=old["fitting"]["inventory"], rows=768, both_pages=768,
                     symmetry_checks=768, fits=9))
    _work(fit["heads"], 768)
    digests = set()
    for mode, h in fit["heads"].items():
        keys(h, ("updates", "fitted_coordinates", "scalars", "digest", "work"))
        if mode in OLD:
            need(h == old["fitting"]["heads"][mode])
        else:
            _match(h, dict(updates=192, fitted_coordinates=1, scalars=192))
        need(type(h["digest"]) is str and re.fullmatch("[a-f0-9]{64}", h["digest"]))
        digests.add(h["digest"])
    need(len(digests) == 9)
    decisions = data["decisions"]
    keys(decisions, (*PANELS, "joint"))
    keys(data["displacement"], PANELS)
    recovered = []
    total = fit["rows"]
    for source, names in PANELS.items():
        panels, outcomes = data[source], decisions[source]
        keys(panels, names)
        keys(outcomes, ("challenges", "recovered"))
        keys(outcomes["challenges"], CHALLENGES)
        for k in names:
            prev = old["panels"][k] if source == "reused" else None
            _panel(panels[k], k, prev, prev["inventory"] if prev else fresh[k])
            total += panels[k]["rows"]
        for k in ("common", "split", "unseen"):
            need(panels[k]["both_pages"] == panels["fresh"]["both_pages"])
            need(all(panels[k]["scores"][m] == panels["fresh"]["scores"][m] for m in SCALARS))
            need(all(panels[k]["gains"][m] == panels["fresh"]["gains"][m] for m in SCALARS[1:]))
        _displacement(data["displacement"][source], panels)
        passed = []
        for k in CHALLENGES:
            gains = panels[k]["gains"]
            strict = panels[k]["scores"]["centered"]["strict"] > 96
            win = strict and min(gains["null"]["mean"], gains["add"]["mean"]) > 0
            rule = dict(strict_majority=strict, recovery=win, roles=gains["pooled"]["mean"] > 0,
                        both_tables=min(gains["aligned"]["mean"], gains["cross"]["mean"]) > 0)
            keys(outcomes["challenges"][k], rule)
            _match(outcomes["challenges"][k], rule)
            passed.append(win)
        recovered.append(all(passed))
        need(outcomes["recovered"] is recovered[-1])
    need(total == data["direct"] and decisions["joint"] is all(recovered))


def render(data):
    verify(data)
    status = {True: "pass", False: "fail"}
    decisions = data["decisions"]
    lines = [
        "# Can page similarity transfer across slots and IDs?", "",
        "[Registered design](DESIGN.md) · [Method](README.md) · [Full aggregate](result.json)", "",
        f"**New layouts (primary) {status[decisions['replica']['recovered']]}. "
        f"Reused layouts {status[decisions['reused']['recovered']]}. "
        f"Joint screen {status[decisions['joint']]}.**", "",
        "Each challenge requires lower centered loss than both null and additive and more than "
        "96 strict wins over the other answer. Greedy chooses among all 96 tokens. P is the "
        "geometric mean probability of the observed token. Complete requires all 16 greedy "
        "answers in one layout. Tables and Roles are separate loss checks against both "
        "aligned and cross, and against pooled roles, respectively.", "",
        "| Set | Challenge | NLL | P | Greedy /192 | Strict /192 | Complete /12 | Recovery | Tables | Roles |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for source, name in NAMES.items():
        for k in CHALLENGES:
            x = data[source][k]["scores"]["centered"]
            d = decisions[source]["challenges"][k]
            lines.append(f"| {name} | {k} | {x['nll']:.6f} | {x['geometric_probability']:.6f} | "
                         f"{x['correct']} | {x['strict']} | {x['complete']} | {status[d['recovery']]} | "
                         f"{status[d['both_tables']]} | {status[d['roles']]} |")
    lines.extend(["", "## Paired gain over controls", "",
                  "Each cell shows comparator minus centered NLL, followed by whole layouts "
                  "with positive / negative / tied gains at tolerance 1e-12. Positive favors "
                  "centered. The full aggregate includes directions against all eight alternatives.", "",
                  "| Set | Challenge | Null | Additive | Raw | Pooled | Aligned | Cross |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for source, name in NAMES.items():
        for k in CHALLENGES:
            g = data[source][k]["gains"]
            cells = [f"{x['mean']:+.4f} ({x['positive']}/{x['negative']}/{x['tied']})"
                     for x in (g[m] for m in ("null", "add", "raw", "pooled", "aligned", "cross"))]
            lines.append(f"| {name} | {k} | " + " | ".join(cells) + " |")
    lines.extend(["", "## All heads, nats per answer", "",
                  "Centered subtracts within-page collisions from between-page collisions. "
                  "Pooled averages this feature over random balanced page assignments, retaining "
                  "total collision information. Null uses only the intercept. The final four "
                  "columns reproduce the [earlier ID-specific heads](../pair_probability/TABLES.md). "
                  "All four-record panels have 192 rows. The two-record panels each have "
                  "96 rows over 24 shared families.", "",
                  "| Set | Panel | Both pages | " + " | ".join(m.title() for m in HEADS) + " |",
                  "|---|---|" + "---:|"*10])
    for source, names in PANELS.items():
        for k in names:
            p = data[source][k]
            losses = " | ".join(f"{p['scores'][m]['nll']:.5f}" for m in HEADS)
            lines.append(f"| {NAMES[source]} | {k} | {p['both_pages']}/{p['rows']} | {losses} |")
    lines.extend(["", "## Adding distractors", "",
                  "At fixed retrieval, identical additions to both pages cancel in the signed "
                  "histogram difference. The displaced filler tokens can still change this "
                  "vector. A smaller squared norm increases the centered feature. The last "
                  "four columns count only matched additions.", "",
                  "| Set | Retrieval changed | Additions unequal | Matched /192 | Vector changed | Norm lower | Same | Higher |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for source, name in NAMES.items():
        d = data["displacement"][source]
        lines.append(f"| {name} | {d['changed_selection']} | {d['unequal_additions']} | {d['matched_additions']} | "
                     f"{d['different']} | {d['norm_lower']} | {d['norm_same']} | {d['norm_higher']} |")
    lines.extend(["", "## Fitting work and limits", "",
                  "Nine heads each took 192 updates on the same 768 generated examples. FP64 "
                  "counts include intercepts. Each scalar head visits individual IDs and groups "
                  "them by distinct histogram bin, even for null. Earlier heads count unigram "
                  "or pair visits and distinct feature keys. These units omit retrieval, "
                  "auditing and optimization costs and do not measure speed.", "",
                  "| Head | FP64 scalars | Visits per forward | Bins or keys per forward |",
                  "|---|---:|---:|---:|"])
    for m in HEADS:
        h = data["fitting"]["heads"][m]
        w = h["work"]
        distinct = w["bins_per_row"] if m in SCALARS else w["coordinates_per_row"]
        lines.append(f"| {m.title()} | {h['scalars']:,} | {w['visits_per_row']:.0f} | {distinct:.2f} |")
    lines.extend(["", "The capture checked page swaps, independent slot changes and ID renaming on "
                  "3,072 inputs including fitting. Scalar predictions coincide across fresh, common, "
                  "split and unseen by construction. These views count as one invariance check. "
                  "The new 12 layouts share the generator with development data. A single seed "
                  "and aggregate counts cannot estimate training variation or paired loss intervals.", "",
                  "The replay checks aggregate identities, paired arithmetic, decisions and the "
                  "published baseline. It relies on the pinned capture for rowwise checks. The "
                  "new inputs use the lexical oracle only. The readout bypasses neural memory "
                  "and cannot establish natural-language transfer."])
    return "\n".join(lines) + "\n"


def report(path, pin):
    def unique(pairs):
        out = dict(pairs)
        need(len(out) == len(pairs))
        return out

    with Path(path).open("rb") as stream:
        raw = stream.read(1 << 20)
    need(len(raw) < 1 << 20 and sha256(raw).hexdigest() == pin)
    return render(json.loads(raw, object_pairs_hook=unique)) + f"\nAggregate SHA-256 `{pin}`\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(report(args.path, args.sha256), end="")
