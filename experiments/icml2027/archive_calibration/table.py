"""Public checks and Markdown from one separately witnessed result. No NumPy."""

from argparse import ArgumentParser
from math import log
from pathlib import Path

from copy_path.table import _signs
from short_report_262 import GROUPS, count, interval, keys, near, number, require, values
from short_report_262.__main__ import fmt, interval as bounds, row
from short_report_262.evidence import digest, exact, pin, read

from . import (AUDITS, COUNTS, LEVELS, REFERENCES, TOL, VIEWS, decisions,
               header, parents)


def _level(item):
    keys(item["by_domain"], GROUPS)
    mean, en, zh = map(number, values(item))
    require(near(mean, (en+zh)/2), "unbalanced languages")
    return mean, en, zh


def _parts(parts, left, right, supported, *, native=False):
    keys(parts, ("supported", "unsupported"))
    for level in parts.values():
        keys(level, ("mean", "by_domain"))
    for a, b, x, y in zip(_level(parts["supported"]), _level(parts["unsupported"]),
                          values(left), values(right), strict=True):
        require(near(a+b, x-y) and min(a, b) >= -y-TOL and max(a, b) <= x+TOL
                and (supported or near(a, 0.)) and (supported < 10240 or near(b, 0.))
                and (not native or b <= TOL), "inconsistent support contributions")


def _view(item, name, levels, old):
    keys(item, ("counts", "audit", "contributions"))
    c = item["counts"]
    keys(c, COUNTS)
    e, s, four, kept, short, h4, hs, distant, crossed = (count(c[k], 122880) for k in COUNTS)
    require(h4 <= e <= kept <= four <= 4*e and hs <= s <= short <= 12*s
            and e+s <= 10240 and distant+crossed <= four+short, "invalid work or support")
    if name == "intact":
        group = old["activity"]["all"]
        orig = group["views"]["intact"]
        require(e == 10240-group["eligible"] and s == orig["active"] and hs == orig["covered"]
                and short == sum(k["votes"] for k in orig["keys"]), "changed intake")
    if name == "recent":
        require(distant == crossed == 0, "opening in recent view")
    a = item["audit"]
    keys(a, AUDITS)
    err, x, y, pair, excess = (number(a[k], 0) for k in AUDITS)
    require(err <= TOL and max(x, y) <= log(4)+TOL and pair <= log(16)+TOL
            and max(x, y, excess) <= pair+TOL
            and all(v-n <= excess/256+TOL
                    for v, n in zip(values(levels[name]), values(levels["native"]), strict=True)),
            "prefix check")
    _parts(item["contributions"], levels["native"], levels[name], h4+hs, native=True)


def reconcile(data, old, native):
    h = header(old)
    keys(data, (*h, "levels", "views", "critical", "radius", "contrasts", "decision"))
    exact(data, h)
    levels, views = data["levels"], data["views"]
    keys(levels, LEVELS)
    for item in levels.values():
        keys(item, ("mean", "by_domain"))
        require(min(_level(item)) >= 0., "negative loss")
    adaptive = old["results"]["all"]["levels"]["backoff"]
    for name, original in (("adaptive", adaptive), ("native", native)):
        require(all(near(a, b) for a, b in zip(values(levels[name]), values(original), strict=True)),
                "different baseline")
    keys(views, VIEWS)
    for name in VIEWS:
        _view(views[name], name, levels, old)
    short, full = (views[k]["counts"] for k in ("recent", "intact"))
    for longer in (full, views["exchange"]["counts"]):
        require(short["exact"] <= longer["exact"]
                and short["exact_votes"] <= longer["exact_votes"], "invalid crop counts")
    critical, radius = (number(data[k], 0) for k in ("critical", "radius"))
    effects = data["contrasts"]
    keys(effects, REFERENCES)
    for k, e in effects.items():
        keys(e, ("mean", "by_domain", "ci95", "scale", "band95", "sensitivity95",
                 "better", "worse", "tied", "median", "excluded", "trimmed", "contributions"))
        ref, target = levels[k], levels["intact"]
        require(all(near(d, a-b) for d, a, b in zip(_level(e), values(ref), values(target), strict=True)),
                "misoriented comparison")
        m, sd = e["mean"], number(e["scale"], 0)
        interval(e["ci95"])
        require(sd == 0 or sd > 1e-15, "degenerate scale")
        for key, r in (("band95", critical*sd), ("sensitivity95", radius)):
            require(interval(e[key]) == [m-r, m+r], "wrong simultaneous interval")
        _signs(e, ref, target)
        _parts(e["contributions"], ref, target, full["exact_supported"]+full["short_supported"])
    require(any(e["scale"] for e in effects.values()) or critical == 0, "empty family")
    require(digest(data["decision"]) == digest(decisions(effects)), "decision drift")
    return data


def verify(path, expected):
    require(pin(expected), "independent SHA-256 required")
    data = read(Path(path), expected)
    digest(data)
    return reconcile(data, *parents())


def _split(item):
    return " / ".join(fmt(item["contributions"][k]["mean"]) for k in ("supported", "unsupported"))


def render(path, expected):
    d = verify(path, expected)
    rules = d["decision"]
    status = "met" if rules["extra_history"] else "unmet"
    lines = [
        "# Does the calibrated lookup benefit from the opening?", "",
        "F2 at step 11,778, seed 42. Each path reuses the same 4K neural scores with learned "
        "pointer on 40 constructed development histories and 10,240 targets. Loss is in nats per target.",
        "", "Path | Mean | English | Chinese", "---|---:|---:|---:"]
    for k in LEVELS:
        lines.append(row(k, *(f"{v:.8f}" for v in values(d["levels"][k]))))
    lines += ["", "## Gain over each control", "",
              "Positive means lower loss for calibrated intact. Adaptive is the prior intact policy. "
              "Recent and exchange recompute both exact and fallback gates with fresh weights. "
              "The additional-history criterion requires positive lower limits against both. "
              f"It was **{status}**.", "",
              "Control | Gain | English | Chinese | Joint 95% band | Direction | Supported / unsupported",
              "---|---:|---:|---:|---:|---|---:"]
    for k in REFERENCES:
        x = d["contrasts"][k]
        lines.append(row(k, *map(fmt, values(x)), bounds(x["band95"]), rules[k], _split(x)))
    lines += ["", "Control | Pair + / − / tie | Removed | Trimmed | Pointwise 95% | Unscaled 95%",
              "---|---:|---:|---:|---:|---:"]
    for k in REFERENCES:
        x = d["contrasts"][k]
        lines.append(row(k, " / ".join(str(x[m]) for m in ("better", "worse", "tied")),
                         x["excluded"], fmt(x["trimmed"]), bounds(x["ci95"]), bounds(x["sensitivity95"])))
    lines += ["", "The 10,000 paired draws resample ten whole reciprocal pairs per language. "
              f"Approximate simultaneous bands use a fixed bootstrap SD and common critical value "
              f"{d['critical']:.6g}. Zero scales remain unresolved. The trimmed mean removes up to "
              "three positive pairs with largest gain. Pair signs use tolerance 1e−12. Trimming, "
              "pointwise intervals and unscaled bands are descriptive.", "",
              "## Lookup work and native gain", "",
              "View | Exact / short active | Short queries | Exact / short votes | Opening / crossing votes "
              "| Supported targets | Native gain on supported / unsupported",
              "---|---:|---:|---:|---:|---:|---:"]
    for k in VIEWS:
        item = d["views"][k]
        c = item["counts"]
        lines.append(row(k, f"{c['exact']} / {c['short']}", 3*(10240-c["exact"]),
                         f"{c['exact_votes']} / {c['short_votes']}",
                         f"{c['opening_votes']} / {c['crossing_votes']}",
                         c["exact_supported"]+c["short_supported"], _split(item)))
    lines += ["", "Each calibrated path makes 10,240 exact queries. Vote counts include all returned "
              "postings before longest-match filtering. Support uses the selected histogram, intact "
              "for the comparisons and each view’s own for native minus calibrated. Both contributions "
              "use all targets as denominator.", "",
              "Recent omits the first 258,048 IDs. Exchange replaces them with the partner’s opening. "
              "An opening-dependent posting is at least 265,969 positions back even across the join. "
              "Earlier changes can also affect subsequent weights or open local lookups. These paired "
              "measurements on reused packed histories cannot establish natural-document transfer, "
              "neural context use or serving speed. No selection.", "",
              "[Design](DESIGN.md) · [Prior](../backoff_state/TABLES.md)", "",
              f"Aggregate SHA-256 `{expected}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(args.path, args.sha256))
