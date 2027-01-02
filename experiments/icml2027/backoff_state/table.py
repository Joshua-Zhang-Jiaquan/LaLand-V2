"""Public consistency audit of the recorded estimates. Standard library only."""

from argparse import ArgumentParser
from math import log
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from copy_path import table as keyed
from short_report_262 import GROUPS, SLOTS, at_most, count, estimate, interval, keys, near, number, require, values
from short_report_262.__main__ import fmt, interval as bounds, row
from short_report_262.evidence import digest, exact, file_hash, hashes, pin, read

DESIGN = "daa58afa4f86073c9c251f332c79bb2cd5ad11687e430c1d4a8f146849d2156b"
CODE = "6a7ffc858ac6cc665a0c307c2480273be62254abeb4851c159a5c548bdfd2193"
PARENT = "7a389cbb4ad5d81ad0f28232e93bcc671b04c53e7641a634f60b8f01d539769b"
CONTROL = {"base": "Keyed baseline", "fixed": "Fixed prior", "buffer": "Recent keys",
           "exchange": "Exchanged opening"}
POLICIES = {**CONTROL, "backoff": "Adaptive intact"}
VIEWS = ("intact", "buffer", "exchange")
FLAGS = ("active", "covered", "remote", "remote_hit", "crossing")
TOL = 2e-10


def parent():
    files = ["backoff_state/"+k for k in ("__init__", "run", "analysis", "lookup", "reference")]
    files += ["alignment_repair/run", "confirmation_training/binding", "copy_path/table"]
    require(file_hash(HERE / "DESIGN.md") == DESIGN
            and digest(hashes(files)+[keyed.implementation()]) == CODE,
            "unregistered protocol or implementation")
    return keyed.verify(HERE.parent / "copy_path/trained-11778.json", PARENT)


def _counts(item, histories, eligible):
    fields = {k+suffix for k in FLAGS for suffix in ("", "_histories", "_pairs")}
    keys(item, fields | {"keys"})
    parts = item["keys"]
    require(type(parts) is list and len(parts) == 3, "expected three key lengths")
    for part in parts:
        keys(part, (*FLAGS, "votes"))
        require(part["active"] <= count(part["votes"], 4*eligible) <= 4*part["active"],
                "invalid posting count")
    for x in (item, *parts):
        a, c, r, h, b = (count(x[k], eligible) for k in FLAGS)
        require(h <= min(c, r) and max(c, r, b) <= a, "invalid support")
    for k in FLAGS:
        v = [x[k] for x in parts]
        p = count(item[k+"_pairs"], histories//2)
        n = count(item[k+"_histories"], histories)
        require(max(v) <= item[k] <= sum(v) and p <= n <= 2*p and n <= item[k] <= 256*n,
                "unreachable support count")
    for k in ("active", "votes"):
        require(parts[0][k] >= parts[1][k] >= parts[2][k], "non-nested suffix support")
    require(item["active"] == parts[0]["active"], "one-ID coverage mismatch")


def _activity(activity, previous, section):
    keys(activity, ("all", *GROUPS))
    for i, group in enumerate(("all", *GROUPS)):
        a, n = activity[group], (20 if i else 40)
        keys(a, ("eligible", "views", "effects"))
        eligible = count(a["eligible"], n*256)
        require(eligible == n*256-previous["activity"][group]["match"], "wrong gate")
        views = a["views"]
        keys(views, VIEWS)
        for record in views.values():
            _counts(record, n, eligible)
        full, recent, swap = (views[k] for k in VIEWS)
        require(recent["remote"] == recent["crossing"] == 0, "opening in recent crop")
        for alt in (full, swap):
            for small, large in zip(recent["keys"], alt["keys"], strict=True):
                require(all(small[k] <= large[k] for k in ("active", "covered", "votes")),
                        "buffer is not a subset")
        keys(a["effects"], CONTROL)
        for name, item in a["effects"].items():
            fields = {"wins", "losses", "positive", "negative"}
            if name in ("buffer", "exchange"):
                fields.update(("changed", "changed_gain", "unchanged_gain"))
            keys(item, fields)
            wins, losses = (count(item[k], eligible) for k in ("wins", "losses"))
            support = full["active"] + (swap["active"] if name == "exchange" else 0)
            require(wins+losses <= min(support, eligible)
                    and (name != "base" or wins <= full["covered"]), "invalid impact count")
            pos = number(item["positive"], 0)
            neg = number(item["negative"])
            mean = values(section["contrasts"][name])[i]
            require(neg <= 0 and near(pos+neg, mean) and (wins or pos <= 1e-12)
                    and (losses or -neg <= 1e-12), "signed contributions")
            if "changed" in item:
                changed = count(item["changed"], eligible)
                alt = views[name]
                upper = sum(x[k] for x in (full, alt) for k in ("remote", "crossing"))
                require(max(abs(full[k]-alt[k]) for k in FLAGS) <= changed <= upper,
                        "impossible changed-list count")
                x, y = (number(item[k+"_gain"]) for k in ("changed", "unchanged"))
                require(near(x+y, mean) and (changed or x == y == 0),
                        "list change decomposition")
                for gain in (x, y):
                    at_most(neg, gain)
                    at_most(gain, pos)

    def reconcile(total, en, zh):
        if isinstance(total, dict):
            for k in total:
                reconcile(total[k], en[k], zh[k])
        elif isinstance(total, list):
            for triple in zip(total, en, zh, strict=True):
                reconcile(*triple)
        elif type(total) is int:
            require(total == en+zh, "inconsistent total")
        else:
            require(near(total, (en+zh)/2), "inconsistent contributions")
    reconcile(activity["all"], *(activity[d] for d in GROUPS))
    require(activity["all"]["eligible"] == 8390, "wrong number of eligible targets")


def _regret(regret):
    keys(regret, (*list(CONTROL)[1:], "backoff"))
    for name, x in regret.items():
        keys(x, ("worst_token", "worst_prefix", "worst_suffix", "regressions"))
        step, prefix, end = (number(x["worst_"+k]) for k in ("token", "prefix", "suffix"))
        one = log(64/63) if name == "fixed" else log(32/31)
        cap = 256*one if name == "fixed" else log(2)
        require(0 <= step <= one+TOL and 0 <= prefix <= min(cap, 256*step)+TOL
                and end <= prefix and (end > TOL) == (count(x["regressions"], 40) > 0),
                "inconsistent excess NLL")


def _section(section, old, slot, regret, total):
    keys(section, ("levels", "contrasts", "radius"))
    paths, contrasts = section["levels"], section["contrasts"]
    keys(paths, POLICIES)
    keys(contrasts, CONTROL)
    radius = number(section["radius"], 0)
    for level in paths.values():
        estimate(level)
    def points(x):
        return (*values(x), *x["ci95"])
    base, target = paths["base"], paths["backoff"]
    require(all(abs(x-y) <= TOL for x,y in zip(points(base), points(old), strict=True)),
            "keyed baseline changed")
    for name, x in regret.items():
        limit = x["worst_suffix"]/256 if slot == "all" else x["worst_token"]
        for v, b in zip(points(paths[name]), points(base), strict=True):
            at_most(v, b+limit)
    ceiling = 0.
    for name, e in contrasts.items():
        keys(e, ("mean", "ci95", "by_domain", "band95", "median", "better", "worse", "tied",
                 "excluded", "trimmed", "losses_removed", "without_worst"))
        ref = paths[name]
        m, lo, hi = estimate({k:e[k] for k in ("mean","ci95","by_domain")}, signed=True)
        require(all(near(z, x-y) for z,x,y in zip(values(e), values(ref), values(target), strict=True)),
                "misoriented gain")
        band = interval(e["band95"])
        require(band == [m-radius, m+radius] and lo <= band[1]+TOL and hi >= band[0]-TOL,
                "invalid joint band")
        keyed._signs(e, ref, target)
        reverse = dict(mean=-m, ci95=[-hi, -lo], by_domain={k:-v for k,v in e["by_domain"].items()},
                       median=-e["median"], better=e["worse"], worse=e["better"], tied=e["tied"],
                       excluded=e["losses_removed"], trimmed=-number(e["without_worst"]))
        keyed._signs(reverse, target, ref)
        events = total["effects"][name]
        require(e["better"] <= events["wins"] and e["worse"] <= events["losses"],
                "insufficient support for signed pair counts")
        ceiling = max(ceiling, 10*ref["mean"]-m, 10*target["mean"]+m)
    at_most(radius, ceiling)


def _verify(path, expected):
    require(pin(expected), "witnessed result SHA-256 required")
    data = read(Path(path), expected)
    digest(data)
    old = parent()
    meta = dict(version="backoff-state-v1", step=11778, positions=10**10, arm="F2",
                seed=42, select=False, width=524288, opening=258048, split="development",
                population="constructed", pairs=20, targets=10240, design=DESIGN,
                implementation=CODE, parent=PARENT, numpy=old["numpy"])
    keys(data, (*meta, "activity", "regret", "criteria", "max_error", "bootstrap", "results"))
    exact(data, meta)
    require(digest(data["bootstrap"]) == digest(old["bootstrap"])
            and number(data["max_error"], 0) < TOL, "wrong draws or oracle error")
    _regret(data["regret"])
    sections = data["results"]
    keys(sections, SLOTS)
    _activity(data["activity"], old, sections["all"])
    for slot in SLOTS:
        _section(sections[slot], old["results"][slot]["levels"]["keyed"],
                 slot, data["regret"], data["activity"]["all"])
    for kind in ("levels", "contrasts"):
        for label in sections["all"][kind]:
            parts = [values(sections[s][kind][label]) for s in SLOTS]
            require(all(near(v, (x+31*y)/32) for v,x,y in zip(*parts, strict=True)), "slot means")
    wins = [k for k in CONTROL if sections["all"]["contrasts"][k]["band95"][0] > 0]
    require(digest(data["criteria"]) == digest(dict(positive_lower=wins, joint=len(wins)==4)),
            "changed decision")
    return data


def verify(path, expected):
    try:
        return _verify(path, expected)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed public aggregate") from exc


def render(path, expected):
    d = verify(path, expected)
    criterion, results, activity = d["criteria"], d["results"], d["activity"]
    primary = results["all"]
    assessed = "met" if criterion["joint"] else "unmet"
    lines = [
        "# Shorter keys after an exact lookup misses", "",
        "[Design](DESIGN.md) · [Keyed baseline](../copy_path/PRIMARY.md) · [Replay](README.md)", "",
        f"The joint criterion was **{assessed}**. The intact adaptive mixture scored "
        f"{primary['levels']['backoff']['mean']:.7f} nats per target. "
        f"{len(criterion['positive_lower'])} of 4 simultaneous lower bounds exceeded zero.", "",
        "All policies retain the same final F2 keyed prediction and intact four-ID lookup. "
        "Only its 8,390 misses admit shorter keys. Within each length, up to four recent "
        "observed successors vote with multiplicity. The adaptive mixture starts with half "
        "its weight on the baseline and one sixth on each short-key predictor.", "",
        "## All 10,240 targets", "",
        "Positive gain means lower NLL for the intact adaptive mixture. The criterion requires "
        "strictly positive lower bounds against all four controls. The fixed prior reuses the "
        "same weights at each step. Recent keys use the last 266,240 positions. Exchange swaps "
        "the first 258,048 IDs for short-key retrieval alone.", "",
        row("Control", "NLL", "Gain", "Paired 95%", "Joint 95%", "Adaptive loss", "Pairs + / − / ="),
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for name, label in CONTROL.items():
        e = primary["contrasts"][name]
        lo, hi = e["band95"]
        verdict = "lower" if lo > 0 else "higher" if hi < 0 else "unresolved"
        lines.append(row(label, f"{primary['levels'][name]['mean']:.7f}", fmt(e["mean"]),
                         bounds(e["ci95"]), bounds(e["band95"]), verdict,
                         f"{e['better']} / {e['worse']} / {e['tied']}"))
    lines += ["", "## Where the differences occur", "",
              "All entries are gains in nats per target. Trimmed means separately drop up to three "
              "largest positive or three most negative pair effects. Counts in parentheses give "
              "omitted pairs. Block starts cover 320 targets and later slots cover 9,920.", "",
              row("Control", "English", "Chinese", "Block starts", "Later slots", "Pair median",
                  "Drop gains", "Drop losses"), "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in CONTROL.items():
        e = primary["contrasts"][name]
        lines.append(row(label, *(fmt(v) for v in values(e)[1:]),
                         *(fmt(results[s]["contrasts"][name]["mean"]) for s in ("first", "later")),
                         fmt(e["median"]), f"{fmt(e['trimmed'])} ({e['excluded']})",
                         f"{fmt(e['without_worst'])} ({e['losses_removed']})"))
    lines += ["", "## Support at the misses", "",
              "Active means at least one available posting. Covered means the accepted token "
              "had a vote. Remote counts sites with a successor in the opening, at least "
              "265,985 positions back. A crossing key starts there but its successor lies "
              "outside it. Length rows are pooled over both languages and can overlap.", "",
              row("View", "Group", "Misses", "Active", "Covered", "Remote", "Remote correct",
                  "Crossing", "Active pairs", "Votes"), "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for view in VIEWS:
        for lang in ("all", *GROUPS):
            g = activity[lang]
            v = g["views"][view]
            lines.append(row(view, lang, g["eligible"], *(v[k] for k in FLAGS), v["active_pairs"], "—"))
        for j, v in enumerate(activity["all"]["views"][view]["keys"], 1):
            lines.append(row(view, f"length {j}", 8390, *(v[k] for k in FLAGS), "—", v["votes"]))
    lines += ["", "## Token contributions", "",
              "Counts compare NLLs at tolerance 1e-12. Each contribution uses all 10,240 targets "
              "as denominator. Changed and unchanged split the gain by whether the current short "
              "posting lists differ. Previous observations can change posterior weights even when "
              "current lists agree.", "",
              row("Control", "Wins", "Losses", "Positive", "Negative", "Changed sites", "Changed", "Unchanged"),
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in CONTROL.items():
        x = activity["all"]["effects"][name]
        extra = (x["changed"], fmt(x["changed_gain"]), fmt(x["unchanged_gain"])) if "changed" in x else ("—",)*3
        lines.append(row(label, x["wins"], x["losses"], fmt(x["positive"]), fmt(x["negative"]), *extra))
    lines += ["", "## Loss increases over the keyed baseline", "",
              "Each adaptive prefix from reset has at most log(2) nats cumulative excess. "
              "The fixed prior has no such guarantee. The prefix column includes the reset. "
              "Regressions count complete 256-token suffixes worse by over 2e-10 nats.", "",
              row("Policy", "Worst token", "Worst prefix", "Worst suffix", "Regressions /40"),
              "|---|---:|---:|---:|---:|"]
    for name, label in POLICIES.items():
        if name == "base":
            continue
        r = d["regret"][name]
        lines.append(row(label, *(fmt(r["worst_"+k]) for k in ("token", "prefix", "suffix")), r["regressions"]))
    lines += ["", f"Maximum absolute error against independent sequence products was {d['max_error']:.3g} nats.",
              "", "The 10,000 bootstrap draws preserve both directions of ten reciprocal pairs per language. "
              "The joint radius is the 95th percentile of the maximum absolute centered error over the four "
              "contrasts. Pair ties use tolerance 1e-12. The same 40 packed development histories and one "
              "training seed informed this study. The intervals omit that reuse and seed variance. "
              "These results cannot establish natural long-document performance, an improvement to "
              "learned attention or a serving speedup.", "", f"Aggregate SHA-256 \u0060{expected}\u0060"]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(args.path, args.sha256))
