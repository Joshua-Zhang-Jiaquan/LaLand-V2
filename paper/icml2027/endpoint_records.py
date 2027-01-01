"""Check a chronological prefix of reviewed, public cycle-four endpoints.

Run with python -BS endpoint_records.py --through STEP --list-files for the
required external pin keys. Supply a JSON path-to-SHA256 map with --pins FILE.
The default uses only the archived 11,394 regression fixture. --render writes
a compact LaTeX fragment to stdout. No per-document bootstrap is reconstructed.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from cycle_four_records import ARMS, BASE, DOMAINS, LANGS, difference, equal, estimate, need

sys.path.insert(0, str(BASE))
try:
    import boundary_snapshot as b
    from boundary_snapshot.report import verify as verify_boundary
    from gate_margins.table import link, TICKET
    from shared_stages import curve
finally:
    sys.path.pop(0)

GRID = {
    11394: (10882, 11002, 11008, 11136, 11264, 11392, 11394),
    11650: (11394, 11514, 11520, 11648, 11650),
    11778: (11650, 11770, 11778),
}
CASES = "0ba7384a55db25492083cab59fee4d602cb1850cde54abe528c53f8491a6500e"
DESIGN = "410c89ec180f7747489dc892b303a9594d7c8876950e21f1651bbcc5dbe47b21"
TARGET = 0.005


def gates(n):
    return tuple(f"gate_margins/evidence/{a}-{n}.json" for a in ARMS)


def files(n):
    return (
        f"window_gain/evidence/windows-{n}.json",
        f"terminal_cost/evidence/step-{n}.json",
        f"shared_stages/evidence/all-{n}.json",
        f"wide_language/evidence/all-{n}.json",
        *gates(n),
    )


FIXTURE = dict(zip((*gates(10882), *files(11394)), (
    "b43992720b0c8bd6cffed1c2c4175bf47949d31380f2d74029dbe9fb1c454ee1",
    "68f06df832539d9f59dbca2ef6113ad25d39587c8eb1e892fd5beb620e592363",
    "87edab69fc13116543a5ab38c82c3f651c6a143ad77ad7839d21fa654afe0148",
    "624b8ec5245f57a40898827bfcbc800698f88f4f426eded7cb8b231ebfc15753",
    "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
    "a26f269ec17099d23b0137fd8dc4ec070ac3e9313d1c6885620a84c7972620fd",
    "27942ffe1dc242d74af05c2a193329386726150268798498e9bf8e8fb47d2682",
    "77211a06eac2d5098e0d2cb8adff4a31b2f58932a1a5bb1568a0ef1a86626029",
    "1e035f7923ce0d513707ab89f3ce26a93e23769557ca8447cf59991d74a47f40",
    "fbecb394f25bb24f3d971a1c28cc5a866e10d33320c588ee531043367f2a327e",
    "5ea2a1dcb8d93fd4523b4d9e2ba10b0a16479d7941af58c0ef7540e00226e45b",
    "3a45006099e40cb9b289c17b758f4b09acd7462a6fa9c1b534c03ddc2a1253eb",
), strict=True))


def required(through):
    need(type(through) is int and through in GRID)
    return [k for step in GRID if 11394 < step <= through for k in files(step)]


def sources(through):
    """Return the public JSON paths read directly by load and report, once each."""
    endpoints = set(FIXTURE) | set(required(through))
    boundaries = {
        f"boundary_snapshot/evidence/{arm}-{step}.json"
        for arm in ARMS for step in b.STOPS if step <= through
    }
    observations = {
        f"wide_language/evidence/all-{step}.json"
        for n, grid in GRID.items() if n <= through for step in grid[1:-1]
    }
    return endpoints | boundaries | observations | {"shared_overlay/paired-9728.json"}


def load(through=11394, pins=None):
    pins = {} if pins is None else pins
    need(type(pins) is dict and set(pins) == set(required(through)))
    trusted = {**FIXTURE, **pins}
    need(all(map(b.pin, trusted.values())) and len(set(trusted.values())) == len(trusted))
    return through, trusted, {k: b.read(BASE / k, v) for k, v in trusted.items()}


def boundaries(last):
    items = {}
    for arm in ARMS:
        prior = None
        for n in sorted(i for i in b.STOPS if i <= last):
            item = b.read(b.HERE / "evidence" / f"{arm}-{n}.json")
            need((item["arm"], item["step"]) == (arm, n))
            verify_boundary(item, prior)
            items[arm, n] = prior = item
    return items


def grid_rows(n, wide, cost, pin, bounds):
    """The terminal receipt authenticates every intermediate ordinary observation."""
    grid = GRID[n]
    need(set(cost["inputs"]) == {f"all-{i}.json" for i in grid[1:]})
    rows, seen = {}, {}
    for i in grid[1:]:
        name = f"all-{i}.json"
        mark = cost["inputs"][name]
        need(b.pin(mark) and (i != n or mark == pin))
        doc = wide if i == n else b.read(BASE / "wide_language/evidence" / name, mark)
        r = doc["results"]
        need(doc["version"] == "wide-ordinary-v1" and doc["training_width"] == curve.ORDER[n])
        need(tuple(r["arms"]) == ARMS and r["cases"] == CASES and r["split"] == "development")
        need((r["scoring_width"], r["short_width"], r["documents"], r["suffix"],
              r["targets"]["all"], r["seed"], r["draws"]) == (16384, 4096, 256, 256, 65536, 42, 10000))
        for key, step, suffix in (("current", i, ""), ("anchor", grid[0] if i == grid[1] else grid[1], "_anchor")):
            point = doc[key]
            need((point["step"], point["positions"]) == (step, b.positions(step)))
            need(seen.setdefault(step, point) == point)
            cells = r["effects"]["all"]
            for a, obs in zip(ARMS, point["observations"], strict=True):
                need((obs["arm"], obs["step"], obs["positions"]) == (a, step, point["positions"]))
                cell = cells[a + suffix + "_16K"]
                estimate(cell)
                equal(cell["mean"], obs["nll"])
                if step in b.STOPS:
                    src = bounds[a, step]
                    need(obs["boundary"] == b.file_hash(b.HERE / "evidence" / f"{a}-{step}.json"))
                    need((obs["sha256"], obs["size"], obs["sidecar"], obs["dev"], obs["nll"]) ==
                         (src["checkpoint"], src["bytes"], src["sidecars"]["current"],
                          src["sidecars"]["development"], src["development_nll"]))
                need(rows.setdefault((step, a), cell) == cell)
    need(len({o["sha256"] for s in seen.values() for o in s["observations"]}) == len(grid) * 4)
    return rows


def match(n, cost, rows, clock):
    """Recover the smaller terminal budget and its enclosing observations on each arm."""
    grid = GRID[n]
    arms = ARMS[:2]
    pair = cost["results"]["F"][clock]
    hours = {a: [cost["costs"][str(i)][a][clock] for i in grid] for a in arms}
    one, two = (h[-1] for h in hours.values())
    budget = min(one, two)
    need((pair["step"], pair["start"], pair["budget"], pair["baseline_cost"], pair["cost"])
         == (n, grid[0], budget, one, two))
    need(pair["positions"] == b.positions(n) and pair["start_positions"] == b.positions(grid[0]))
    need(pair["start_costs"] == {a: hours[a][0] for a in arms})
    equal(pair["relative_overhead"], two / one - 1)
    equal(pair["overhead_hours"], two - one)
    brackets = {}
    for a, h in hours.items():
        need(0 < h[0] and all(u < v < float("inf") for u, v in zip(h, h[1:])))
        if h[0] > budget:
            brackets[a] = None
            continue
        i = max(k for k, v in enumerate(h) if v <= budget)
        j = min(k for k, v in enumerate(h) if v >= budget)
        brackets[a] = dict(
            earlier=grid[i], later=grid[j], exact=i == j,
            earlier_positions=b.positions(grid[i]), later_positions=b.positions(grid[j]),
            earlier_cost=h[i], later_cost=h[j],
            later_weight=0.0 if i == j else (budget - h[i]) / (h[j] - h[i]),
        )
    available = None not in brackets.values()
    need(pair["brackets"] == brackets and pair["bracketed"] is available)
    need(pair["reason"] == (None if available else "before_first"))
    effects = pair["effects"]
    need(set(effects) == ({"same", "before", "after", "interpolated"} if available else {"same"}))
    for label, s in effects.items():
        for arm, field in zip(arms, ("one_long", "two_long"), strict=True):
            if label == "same":
                left = right = rows[n, arm]
                weight = 0
            else:
                x = brackets[arm]
                left, right = (rows[x[k], arm] for k in ("earlier", "later"))
                weight = {"before": 0, "after": 1, "interpolated": x["later_weight"]}[label]
            cell = s[field]
            estimate(cell)
            for u, v, z in zip(values(left), values(right), values(cell), strict=True):
                equal((1 - weight) * u + weight * v, z)
            if weight in (0, 1):
                same_interval(cell, (left, right)[int(weight)])
        estimate(s["long"])
        difference(s["long"], s["one_long"], s["two_long"])
        r = s["relative"]
        for delta, baseline, rel in zip(values(s["long"]), values(s["one_long"]), values(r), strict=True):
            need(baseline > 0 and rel <= 1)
            equal(rel, delta / baseline)
        lo, hi = r["ci95"]
        need(-float("inf") < lo <= hi <= 1 and set(r["by_domain"]) == set(DOMAINS))
        need(r["target"] == TARGET and r["positive_lower"] is (lo > 0)
             and r["positive_estimate"] is (r["mean"] > 0)
             and r["estimate_at_target"] is (r["mean"] >= TARGET)
             and r["lower_above_target"] is (lo > TARGET))
    first = disagree = None
    if available:
        first = any(not x["exact"] and x["earlier"] == grid[0] for x in brackets.values())
        signs = [(v > 0) - (v < 0) for v in (effects[k]["relative"]["mean"] for k in ("before", "after"))]
        disagree = signs[0] != signs[1]
    need(pair["first_interval"] is first and pair["observed_signs_disagree"] is disagree
         and pair["caution"] is (not available or first or disagree))
    return pair


def values(c):
    return (c["mean"], *(c["by_domain"][d] for d in DOMAINS))


def same_interval(x, y):
    for u, v in zip(x["ci95"], y["ci95"], strict=True):
        equal(u, v)


def same_cell(x, y):
    same_interval(x, y)
    for u, v in zip(values(x), values(y), strict=True):
        equal(u, v)


def counts(injected, gate, n):
    total = injected["all"]
    need(set(injected) == {"all", *LANGS})
    for domain, r in injected.items():
        need(type(r["min_gap"]) is int and type(r["n"]) is int
             and r["n"] == (40 if domain == "all" else 20))
        need(r["hit"] <= r["shortlist_hit"] <= r["candidate_hit"])
        need(r["latest"] + r["stale"] <= r["n"] and r["net"] == r["exact"] - r["removed"])
        need(0 < r["min_gap"] < curve.ORDER[n] and (n != 11778 or r["min_gap"] > 262144))
        for k in ("latest", "stale", "unrelated", "candidate_hit", "shortlist_hit",
                  "hit", "region_hit", "first", "exact", "removed", "net"):
            need(type(r[k]) is int and 0 <= r[k] <= r["n"])
            if domain == "all":
                need(r[k] == sum(injected[d][k] for d in LANGS))
        if domain != "all":
            for k in ("min_gap", "candidate_hit", "shortlist_hit", "hit", "region_hit", "exact", "removed", "net"):
                need(r[k] == gate[domain][k])
    need(total["min_gap"] == min(injected[d]["min_gap"] for d in LANGS))


def panels(n, w, q, wide, cards, bounds, old):
    width = curve.ORDER[n]
    v = w["results"]
    need((w["version"], w["ticket"], w["step"], w["cap"], w["positions"], w["split"],
          w["seed"], v["seed"], v["draws"]) ==
         ("cycle-four-window-gain-v1", TICKET, n, width, b.positions(n), "development", 42, 42, 10000))
    need(v["ordinary"]["cases"] == CASES and v["injected"]["cap"] == width)
    need(v["ordinary"]["targets"] != v["constructed"]["targets"] and b.pin(v["injected"]["cases"]))
    need(set(w["readers"]) == set(q["readers"]) == set(v["injected"]["arms"]) == set(ARMS))
    for tag, size, cap, domains in (("ordinary", 256, 16384, DOMAINS), ("constructed", 40, width, LANGS)):
        part = v[tag]
        need((part["documents"], part["suffix"], part["cap"]) == (size, 256, cap))
        need(b.pin(part["cases"]) and b.pin(part["targets"]))
        m = part["metrics"]["nll"]
        for a in ARMS:
            for suffix in ("_4k", "_full", "_gain"):
                estimate(m[a + suffix], domains)
                if suffix != "_gain":
                    need(min(m[a + suffix]["by_domain"].values()) >= 0)
            difference(m[a + "_gain"], m[a + "_4k"], m[a + "_full"])
        estimate(m["F2_vs_F1_full"], domains)
        difference(m["F2_vs_F1_full"], m["F1_full"], m["F2_full"])
    ordinary = v["ordinary"]["metrics"]["nll"]
    cells = wide["results"]["effects"]["all"]
    for a, obs, card in zip(ARMS, wide["current"]["observations"], cards, strict=True):
        entry = w["readers"][a]
        header = q["readers"][a]["header"]
        need(entry["blocked"] is None and entry["reported_gate"] is card["passed"] is True)
        need(entry["corpus"] == wide["current"]["corpus"] and header["boundary"] == obs["boundary"])
        need(entry["checkpoint"] == obs["sha256"])
        need(header["identity"] == dict(arm=a, step=n, positions=b.positions(n), cycle=4,
             checkpoint=obs["sha256"], release=b.RELEASE, source=b.SOURCE, seed=42))
        gate = card["primary"]["domains"]
        counts(v["injected"]["arms"][a], gate, n)
        for suffix, metric, key in (("_full", "_16K", "native16"), ("_4k", "_4K", "short")):
            same_cell(ordinary[a + suffix], cells[a + metric])
            for d in DOMAINS:
                equal(ordinary[a + suffix]["by_domain"][d], gate[d][key])
    same_cell(cells["F2_vs_F1"], ordinary["F2_vs_F1_full"])
    # Reuse the single-reader reference checks on F2 within the all-reader release.
    f2 = q["readers"]["F2"]
    curve.check(n, dict(q, readers={"F2": f2}, differences=None), old, bounds["F2", n])
    curve.subtract(q["differences"]["F1_minus_F2"]["native"]["base"],
                   q["readers"]["F1"]["native"]["base"], f2["native"]["base"])
    revision = v["injected"]["arms"]["F2"]["all"]
    return dict(
        history=v["constructed"]["metrics"]["nll"]["F2_gain"],
        latest=revision["latest"] / 40, stale=revision["stale"] / 40,
        shared=f2["native"]["base"], reference=q["qwen"]["base"], gap=f2["gap"]["base"],
    )


def report(data):
    through, pins, docs = data
    need(set(docs) == set(pins) == set(FIXTURE) | set(required(through)))
    bounds = boundaries(through)
    old = b.read(BASE / "shared_overlay/paired-9728.json", curve.OLD)["results"]
    previous, prior, out = None, {}, {}
    for n in (10882, *(s for s in GRID if s <= through)):
        cards = [docs[k] for k in gates(n)]
        for a, card in zip(ARMS, cards, strict=True):
            need((card["step"], card["arm"]) == (n, a) and card["passed"] is True)
            link(card, prior, bounds)
            prior[a, n] = card
        if n == 10882:
            continue
        w, t, q, wide = (docs[k] for k in files(n)[:4])
        need((t["version"], t["step"], t["seed"], t["split"], t["trained_width"], t["positions"],
              t["design"], t["ordered"], t["parents"], t["draws"], t["targets"], t["windows"]) ==
             ("terminal-cost-v1", n, 42, "development", curve.ORDER[n], b.positions(n),
              DESIGN, CASES, 256, 10000, 65536, [4096, 16384]))
        need(t["eligible_for_selection"] is False and t["primary"] is (n == 11778))
        need(set(t["costs"]) == set(map(str, GRID[n])) and t["units"] == "aggregate H100 hours")
        need(all(set(x) == set(ARMS) for x in t["costs"].values()))
        need(set(t["results"]) == {"F", "H"} and set(t["boundaries"]) == set(ARMS))
        if previous is not None:
            need(t["costs"][str(GRID[n][0])] == previous)
        previous = t["costs"][str(n)]
        for (a, i), rec in bounds.items():
            if i <= n:
                need(t["boundaries"][a][str(i)] == b.digest(rec))
            if i in GRID[n]:
                clocks = t["costs"][str(i)][a]
                equal(clocks["credited_hours"], rec["cumulative_optimizer_gpu_hours"])
                equal(clocks["trainer_hours"], rec["cumulative_trainer_gpu_hours"])
        rows = grid_rows(n, wide, t, pins[files(n)[3]], bounds)
        result = panels(n, w, q, wide, cards, bounds, old)
        for clock in ("credited_hours", "trainer_hours"):
            result[clock] = match(n, t, rows, clock)
        same = result["credited_hours"]["effects"]["same"]
        need(same == result["trainer_hours"]["effects"]["same"])
        same_cell(same["long"], wide["results"]["effects"]["all"]["F2_vs_F1"])
        out[n] = result
    return out


def _estimate(cell, scale=1):
    lower, upper = cell["ci95"]
    return (
        rf"\({scale * cell['mean']:+.3f}\)",
        rf"\([{scale * lower:.3f},\!{scale * upper:.3f}]\)",
    )


def _column(step, result):
    pair = result["credited_hours"]
    gain = interval = flags = "---"
    if pair["bracketed"]:
        relative = pair["effects"]["interpolated"]["relative"]
        gain, interval = _estimate(relative, 100)
        if pair["caution"]:
            gain += r"\textsuperscript{*}"
        flags = "/".join(
            "Y" if relative[k] else "N" for k in ("estimate_at_target", "lower_above_target")
        )
    return (
        f"{curve.ORDER[step]:,}",
        f"{pair['budget']:.1f}",
        gain,
        interval,
        flags,
        *_estimate(result["history"]),
        f"{100 * result['latest']:.1f}/{100 * result['stale']:.1f}",
        *_estimate(result["gap"]),
    )


def _render(rows):
    """Lay out the verified chronological prefix in one column."""
    need(rows and tuple(rows) == tuple(GRID)[:len(rows)])
    columns = [_column(n, row) for n, row in rows.items()]
    labels = (
        "Width", "H100 hours", r"16K gain (\%)", r"95\% CI", "Target",
        "Packed gain", r"95\% CI", r"Latest/stale (\%)", "Byte gap", r"95\% CI",
    )
    header = "Step & " + " & ".join(f"{n:,}" for n in rows)
    align = "@{}l" + "r" * len(rows) + "@{}"
    body = "\n".join(
        " & ".join((label, *values)) + r" \\"
        for label, values in zip(labels, zip(*columns, strict=True), strict=True)
    )
    reference = rows[11394]["reference"]["mean"]
    return rf"""\subsection{{Development at common training cost}}
\begin{{table}}[!ht]
\caption{{Development by training step. Width counts training
positions per sequence. The 16K gain gives F2's relative loss
reduction over F1 on 256 ordinary texts at the smaller retained
optimizer budget. The remaining outcomes use observed F2 weights.}}
\label{{tab:endpoint}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular}}{{{align}}}
\toprule
{header} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}

Table~\ref{{tab:endpoint}} interpolates document losses within each
stage to match H100 hours. Dashes indicate no overlap. A star
marks the first interpolation interval or disagreeing signs at
the two observed endpoints. Target records whether the 16K gain
reaches \(0.5\%\) and whether its lower limit exceeds that threshold.

Packed gain is 4K minus full-width loss in nats per token on 40
constructed histories. Latest and stale answer rates use 40
injected probes. On 16 shared 4K texts, byte gap is F2 minus
Qwen3.5-4B ({reference:.3f} bits per UTF-8 byte). A negative gap
favors F2. Paired intervals use 10,000 stratified draws at seed
42 and omit timing, interpolation and training uncertainty.
Only step 11,778 is the primary endpoint. These diagnostics
cannot confirm the effect or justify scaling.
"""


def render(data):
    return _render(report(data))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=GRID, default=11394)
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--list-files", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.list_files:
        print(json.dumps(required(args.through), indent=2))
    else:
        data = load(args.through, b.read(args.pins) if args.pins else None)
        if args.render:
            print(render(data), end="")
        else:
            report(data)
