"""Independently reconcile the interim fixed-window aggregate with the public gates.

No development packets are read. Raw case pairing, transition interiors and
the resampling distribution remain authenticated by the upstream review.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/fixed.tex"
OLD, NEW = "10882", "11394"
CHANGE = f"{OLD}-{NEW}"
STEPS = {OLD: (65536, 6778774528), NEW: (131072, 7852516352)}
ARMS = ("F1", "F2", "H1", "H2")
LANG = ("english", "chinese")
PARTS = ("all", "first", "later")
FAMILY = ("absolute", "change", "advantage", "interaction")
STATES = ("latest", "stale", "other")
EDIT = ("latest", "stale", "exact", "removed", "unrelated")
TICKET = "8c8a47ad74b4774793579db94277efc160a8f7e95d2afef6a548078b6602a522"
FIXED = "fixed_131/evidence/step-11394.json"
WINDOW = {k: f"window_gain/evidence/windows-{k}.json" for k in STEPS}
GATE = {(k, a): f"gate_margins/evidence/{a}-{k}.json" for k in STEPS for a in ARMS}
BOUNDARY = {(k, a): f"boundary_snapshot/evidence/{a}-{k}.json" for k, a in GATE}
BOUNDARIES = tuple(BOUNDARY.values())
# Only independently reviewed digests go here. Refuse to render an incomplete panel.
SOURCES = {
    FIXED: "8460acda1985f0a23f3fecb0f456c8d8db1373ef052a8d3458025bc6706f21cc",
    WINDOW[NEW]: "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
    GATE[NEW, "H2"]: "3a45006099e40cb9b289c17b758f4b09acd7462a6fa9c1b534c03ddc2a1253eb",
    WINDOW[OLD]: "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982",
    GATE[OLD, "F1"]: "b43992720b0c8bd6cffed1c2c4175bf47949d31380f2d74029dbe9fb1c454ee1",
    GATE[OLD, "F2"]: "68f06df832539d9f59dbca2ef6113ad25d39587c8eb1e892fd5beb620e592363",
    GATE[OLD, "H1"]: "87edab69fc13116543a5ab38c82c3f651c6a143ad77ad7839d21fa654afe0148",
    GATE[OLD, "H2"]: "624b8ec5245f57a40898827bfcbc800698f88f4f426eded7cb8b231ebfc15753",
    GATE[NEW, "F1"]: "1e035f7923ce0d513707ab89f3ce26a93e23769557ca8447cf59991d74a47f40",
    GATE[NEW, "F2"]: "fbecb394f25bb24f3d971a1c28cc5a866e10d33320c588ee531043367f2a327e",
    GATE[NEW, "H1"]: "5ea2a1dcb8d93fd4523b4d9e2ba10b0a16479d7941af58c0ef7540e00226e45b",
}
DESIGN = "df198be89069ddc97f55e734a10485c59780d6c28470de22af76de14219b2706"
CODE = {
    "__init__.py": "dd6d3102981763457b4e0354737daa2ef1515b9584e2ab6187cc0ce621a15fa9",
    "__main__.py": "8dbe6c40111af2197d047c1825040d3c179a226702f86362349f8debf7d3df7b",
}


def need(condition, why="inconsistent fixed-window evidence"):
    if not condition:
        raise ValueError(why)


def pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _published(name):
    path = INPUTS / name
    need(path.is_file() and not path.is_symlink(), name)
    return path.read_bytes()


def load(fetch=_published):
    def checked(name, expected):
        need(pin(expected), name)
        raw = fetch(name)
        need(sha256(raw).hexdigest() == expected, name)
        return raw

    for name, expected in SOURCES.items():
        need(pin(expected), "independent approval required for " + name)
    for name, expected in {**CODE, "DESIGN.md": DESIGN}.items():
        checked("fixed_131/" + name, expected)
    data = {name: json.loads(checked(name, h)) for name, h in SOURCES.items()}
    for (k, a), name in BOUNDARY.items():
        data[name] = json.loads(checked(name, data[FIXED]["readers"][k][a]["boundary"]))
    return data


def fields(row, **expected):
    need(all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()))


def number(v):
    need(type(v) in (float, int) and math.isfinite(v))
    return v


def count(v, n=40):
    need(type(v) is int and 0 <= v <= n)
    return v


def equal(x, y):
    need(math.isclose(number(x), number(y), rel_tol=2e-12, abs_tol=2e-12))


def same(x, y):
    for u, v in zip(x, y, strict=True):
        equal(u, v)


def limits(bounds):
    need(type(bounds) is list and len(bounds) == 2 and number(bounds[0]) <= number(bounds[1]))
    return bounds


def cell(row, domains=LANG):
    d = row["by_domain"]
    need(set(d) == set(domains))
    limits(row["ci95"])
    values = tuple(number(d[k]) for k in domains)
    equal(row["mean"], math.fsum(values) / len(domains))
    return (row["mean"], *values)


def duplicate(left, right):
    same(cell(left), cell(right))
    same(left["ci95"], right["ci95"])


def minus(left, right):
    return tuple(a - b for a, b in zip(left, right, strict=True))


def split(series):
    need(set(series) == set(PARTS))
    out = {k: cell(series[k]) for k in PARTS}
    for avg, first, later in zip(*out.values(), strict=True):
        equal(avg, (first + 31 * later) / 32)
    return out


def primary(window, arm):
    """Return whole, first and remaining losses or gains in each stratum."""
    m = window["results"]["constructed"]["metrics"]
    data = {}
    for suffix in ("4k", "full", "gain"):
        key = arm + "_" + suffix
        overall, first = (cell(m[which][key]) for which in ("nll", "first"))
        later = tuple((32 * x - y) / 31 for x, y in zip(overall, first, strict=True))
        data[suffix] = dict(all=overall, first=first, later=later)
    for part in PARTS:
        a, b = data["4k"][part], data["full"][part]
        need(min(*a, *b) > 0)
        same(minus(a, b), data["gain"][part])
    return data


def outcomes(x, n):
    for name in EDIT:
        count(x[name], n)
    need(x["latest"] + x["stale"] <= n)


def injected(x, domains):
    """Check a *primary* retrieval panel against its own gate only."""
    need(set(x) == {"all", *LANG})
    for d, n in (("all", 40), ("english", 20), ("chinese", 20)):
        z = x[d]
        outcomes(z, n)
        fields(z, n=n, net=z["exact"] - z["removed"])
        need(count(z["hit"], n) <= count(z["shortlist_hit"], n) <= count(z["candidate_hit"], n))
        count(z["region_hit"], n)
        if d in LANG:
            fields(
                domains[d],
                **{
                    key: z[key]
                    for key in (
                        "candidate_hit",
                        "shortlist_hit",
                        "hit",
                        "region_hit",
                        "exact",
                        "removed",
                        "net",
                        "min_gap",
                    )
                },
            )
    for name in (*EDIT, "hit", "shortlist_hit", "candidate_hit", "region_hit"):
        need(x["all"][name] == sum(x[d][name] for d in LANG))
    equal(x["all"]["min_gap"], min(x[d]["min_gap"] for d in LANG))


def revision(edits, early, late):
    """Pair 131K trials only. The 65K endpoint has different injection cases."""
    need(set(edits) == {"all", *LANG})
    for d, n in (("all", 40), ("english", 20), ("chinese", 20)):
        r = edits[d]
        need(set(r) == {"start", "end", "transitions", "learned", "lost"})
        m = r["transitions"]
        need(len(m) == 3 and all(len(t) == 3 for t in m))
        need(sum(count(x, n) for t in m for x in t) == n)
        for name, tab in (("start", m), ("end", tuple(zip(*m, strict=True)))):
            z = r[name]
            need(set(z) == set(EDIT))
            outcomes(z, n)
            need([sum(t) for t in tab] == [z["latest"], z["stale"], n - z["latest"] - z["stale"]])
        fields(r, learned=m[1][0] + m[2][0], lost=m[0][1] + m[0][2])
        fields(r["end"], **{k: late[d][k] for k in EDIT})
        if d in LANG:
            # Extra gate summaries retain only these two of the five outcomes.
            fields(r["start"], exact=early[d]["exact"], removed=early[d]["removed"])
            fields(early[d], min_gap=late[d]["min_gap"])
    for name in ("start", "end"):
        for key in EDIT:
            need(edits["all"][name][key] == sum(edits[d][name][key] for d in LANG))
    for i in range(3):
        for j in range(3):
            need(
                edits["all"]["transitions"][i][j]
                == sum(edits[d]["transitions"][i][j] for d in LANG)
            )


def links(data):
    x = data[FIXED]
    fields(
        x,
        version="fixed-131-v1",
        design=DESIGN,
        code=CODE,
        ticket=TICKET,
        step=int(NEW),
        split="development",
        width=131072,
        primary=False,
        exploratory=True,
        seed=42,
        transitions=list(STATES),
        panels=dict(constructed=40, trials=40, targets=256, domains=list(LANG)),
    )
    fields(x["bootstrap"], draws=10000, seed=42, generator="PCG64")
    r = x["readers"]
    need(set(r) == set(STEPS))
    commitments = x["cases"]
    need(
        set(commitments) == {"constructed", "rows", "trials"}
        and all(map(pin, commitments.values()))
    )
    need(len(set(commitments.values())) == 3)
    witnesses = set()
    targets = {}
    for k, (width, positions) in STEPS.items():
        w = data[WINDOW[k]]
        fields(
            w,
            version="cycle-four-window-gain-v1",
            step=int(k),
            positions=positions,
            seed=42,
            split="development",
            cap=width,
            ticket=TICKET,
        )
        z = w["results"]
        fields(z, draws=10000, seed=42)
        for label, cap, n in (("ordinary", 16384, 256), ("constructed", width, 40)):
            fields(z[label], cap=cap, documents=n, suffix=256)
            h = z[label]["targets"]
            need(pin(h) and targets.setdefault(label, h) == h)
        fields(z["injected"], cap=width)
        fields(z["ordinary"], cases=commitments["rows"])
        for panel, label in (("constructed", "constructed"), ("injected", "trials")):
            h = z[panel]["cases"]
            need(pin(h) and (h == commitments[label]) == (k == NEW))
        need(set(r[k]) == set(w["readers"]) == set(z["injected"]["arms"]) == set(ARMS))
        need(len({w["readers"][a]["corpus"] for a in ARMS}) == 1)
        for a in ARMS:
            obs = r[k][a]
            b, g = data[BOUNDARY[k, a]], data[GATE[k, a]]
            fields(
                b,
                version="cycle-four-checkpoint-v1",
                step=int(k),
                positions=positions,
                seed=42,
                arm=a,
                width=width,
                reported_gate=True,
            )
            fields(
                g,
                arm=a,
                seed=42,
                step=int(k),
                passed=True,
                registration=TICKET,
                split="development",
            )
            fields(w["readers"][a], checkpoint=b["checkpoint"], reported_gate=True, blocked=None)
            side = b["sidecars"]
            fields(
                obs,
                checkpoint=b["checkpoint"],
                positions=positions,
                primary=side["development"],
                panel=side["extra"] if k == OLD else side["development"],
                decision=g["chain"],
            )
            need(
                set(obs) == {"checkpoint", "positions", "boundary", "primary", "panel", "decision"}
            )
            need((obs["primary"] != obs["panel"]) == (k == OLD) and ("extra" in side) == (k == OLD))
            need(all(pin(obs[name]) for name in obs if name != "positions"))
            witnesses.update(
                obs[name] for name in ("checkpoint", "boundary", "decision", "panel", "primary")
            )
            need(
                g["reports"][k] == obs["primary"] and g["reports"].get("extra") == side.get("extra")
            )
            if k == NEW:
                prior = data[GATE[OLD, a]]
                need(g["extra"] is None and g["previous"] == prior["chain"])
                for step in ("8834", OLD):
                    need(g["reports"][step] == prior["reports"][step])
            ordinary = z["ordinary"]["metrics"]["nll"]
            equal(ordinary[a + "_full"]["mean"], b["development_nll"])
            for label, span in (("primary", width), ("extra", 131072)):
                if label == "extra" and k == NEW:
                    continue
                card = g[label]
                fields(card, width=span, passed=True, failed=[])
                domains = card["domains"]
                for score, slot in (("short", "_4k"), ("native16", "_full")):
                    item = ordinary[a + slot]
                    cell(item, (*LANG, "math", "qa"))
                    for domain, value in item["by_domain"].items():
                        equal(domains[domain][score], value)
                for d in LANG:
                    m = domains[d]
                    need(0 < count(m["min_gap"], span) < span and count(m["region_hit"], 20) >= 14)
                    need(count(m["exact"], 20) - count(m["removed"], 20) == m["net"] >= 2)
            injected(z["injected"]["arms"][a], g["primary"]["domains"])
    # Per reader, five distinct earlier links and four later ones.
    need(len(witnesses) == 9 * len(ARMS))


def family(group, expected):
    radius = number(group["radius"])
    need(radius >= 0 and set(group["contrasts"]) == set(FAMILY))
    positive = []
    for name, v in zip(FAMILY, expected, strict=True):
        r = group["contrasts"][name]
        same(cell(r), v)
        a, b = count(r["positive"]), count(r["negative"])
        need(a + b <= 40)
        for sign, n in ((1, a), (-1, b)):
            # Every strictly positive stratum requires at least one positive row.
            need(n >= sum(sign * x > 0 for x in cell(r)[1:]))
            if n == 0:
                need(all(sign * x <= 0 for x in (*cell(r), *r["ci95"])))
        lo, hi = limits(r["band95"])
        need(lo == r["mean"] - radius and hi == r["mean"] + radius)
        positive.append(lo > 0)
    fields(
        group,
        absolute_supported=positive[0],
        absolute_and_change=all(positive[:2]),
        two_read_advantage_and_change=all(positive[2:]),
    )


def check(data):
    links(data)
    z = data[FIXED]["results"]
    need(set(z) == {"levels", "changes", "families", "adjacent"})
    need(set(z["levels"]) == set(STEPS) and set(z["adjacent"]) == {OLD})
    need(set(z["changes"]) == set(z["families"]) == {CHANGE})
    changes, groups = z["changes"][CHANGE], z["families"][CHANGE]
    need(set(changes) == set(z["adjacent"][OLD]) == set(ARMS) and set(groups) == {"F", "H"})
    scores = {}
    for k in STEPS:
        w = data[WINDOW[k]]
        metrics = w["results"]["constructed"]["metrics"]
        need(set(z["levels"][k]) == set(ARMS))
        for a in ARMS:
            item = z["levels"][k][a]
            need(set(item) == {"nll_4k", "nll_131k", "gain"})
            ordinary = primary(w, a)
            short = ordinary["4k"]
            gains = split(item["gain"])
            full = {s: minus(short[s], gains[s]) for s in PARTS}
            need(all(min(row) > 0 for row in full.values()))
            duplicate(item["nll_4k"], metrics["nll"][a + "_4k"])
            same(cell(item["nll_131k"]), full["all"])
            scores[k, a] = dict(nll_4k=short, nll_131k=full, gain=gains)
            if k == NEW:
                duplicate(item["nll_131k"], metrics["nll"][a + "_full"])
                duplicate(item["gain"]["all"], metrics["nll"][a + "_gain"])
                duplicate(item["gain"]["first"], metrics["first"][a + "_gain"])
            else:
                margin = split(z["adjacent"][k][a])
                for s in PARTS:
                    same(margin[s], minus(ordinary["full"][s], full[s]))

    latest = data[WINDOW[NEW]]["results"]
    for a, r in changes.items():
        need(set(r) == {"nll_4k", "nll_131k", "gain", "revision"})
        early, late = scores[OLD, a], scores[NEW, a]
        delta = minus(late["gain"]["all"], early["gain"]["all"])
        same(cell(r["gain"]), delta)
        for name in ("nll_4k", "nll_131k"):
            observed = split(r[name])
            for s in PARTS:
                same(observed[s], minus(early[name][s], late[name][s]))
        # Deliberately never feed a primary 65K trial into this comparison.
        revision(
            r["revision"], data[GATE[OLD, a]]["extra"]["domains"], latest["injected"]["arms"][a]
        )
    for label, group in groups.items():
        one, two = label + "1", label + "2"
        end = scores[NEW, two]["gain"]["all"]
        rows = group["contrasts"]
        diff = minus(end, scores[NEW, one]["gain"]["all"])
        change = cell(changes[two]["gain"])
        family(group, (end, change, diff, minus(change, cell(changes[one]["gain"]))))
        duplicate(rows["absolute"], z["levels"][NEW][two]["gain"]["all"])
        duplicate(rows["change"], changes[two]["gain"])
        duplicate(
            rows["advantage"], latest["constructed"]["metrics"]["nll"][two + "_vs_" + one + "_gain"]
        )
    return z


def render(data):
    z = check(data)
    old = z["levels"][OLD]["F2"]["gain"]["all"]
    rows = z["families"][CHANGE]["F"]["contrasts"]
    delta = rows["change"]["mean"]
    point = rows["interaction"]
    lo, hi = point["band95"]
    same_weights = z["adjacent"][OLD]["F2"]["all"]
    return rf"""\paragraph{{Matched 131K histories.}}
We scored the same 256 targets per history on 40 constructed
development histories (20 per language). Let \(G\) be 4K minus
131K loss in nats per target. Positive values favor 131K.
For F2, \(G\) was \({old['mean']:+.5f}\) at step 10,882 and
\({rows['absolute']['mean']:+.5f}\) at 11,394, a change of
\({delta:+.5f}\). The change for F2 minus the change for F1
was \({point['mean']:+.5f}\) (simultaneous 95\% band
\([{lo:+.5f},{hi:+.5f}]\) over four flat-reader contrasts,
10,000 paired history resamples within language).
At fixed F2 weights from step 10,882, 65K minus 131K loss
was \({same_weights['mean']:+.5f}\).
This exploratory interim comparison reuses one seed and
cannot separate training width from additional exposure.
"""


def verify():
    expected = render(load())
    need(TEX.is_file() and TEX.read_text() == expected)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render(load()))
    verify()
