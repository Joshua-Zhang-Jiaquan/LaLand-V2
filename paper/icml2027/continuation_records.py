"""Check public 262K continuation results without reading histories or resampling.

Aggregate losses, signs and empirical quantiles are pinned observations.
Rebuild gains, simultaneous bands, decisions and checks across parent reports.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite, log
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / "experiments/icml2027"
TEX = ROOT / "results/continuation.tex"
SHORT = "short_report_262/trained-11650.json"
COPY = "copy_path/trained-11650.json"
FLOOR = "mass_floor/development.json"
PROJECT = "posterior_projection/development.json"
SOURCES = {
    SHORT: "faa9eaf3c4acd0b40a9e0dcb087d6c45932dbfeec2b4426b895423c950c60c1b",
    COPY: "251c14d472352dc24cb3729bb96efe031544e3ac90147fb5cf36de7308306ffe",
    FLOOR: "b86c55aed2877fd1bccff3653a3f726b62f621d3c8503ade544fe5b08a5fca2b",
    PROJECT: "c4d33049d30f3ce85d609f24b96af4208e0b0f7a6fa502bfd92f26992435483e",
}
LANG = ("english", "chinese")
VIEWS = ("intact", "truncated", "exchanged")
SCOPES = dict(
    native_long="long.native", same_index="long.full", local="short.local",
    distance="short.buffer", exchange="short.exchange",
)
CARRY = ("near", "full", "local", "fixed", "scalar", "buffer", "exchange")
MIX = ("buffer", "half", "cap", "truncated", "exchanged")
PROJECTION = ("buffer", "cap", "proposal", "line", "truncated", "exchanged")
CAP = log(2) / 4


def need(ok):
    if not ok:
        raise ValueError("inconsistent 262K continuation evidence")


def equal(x, y):
    need(isclose(x, y, rel_tol=0, abs_tol=2e-11))


def encoded(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def fields(row, **expected):
    need(encoded({k: row.get(k) for k in expected}) == encoded(expected))


def load(base=None):
    records = {}
    for path, pin in SOURCES.items():
        blob = ((BASE if base is None else Path(base)) / path).read_bytes()
        need(sha256(blob).hexdigest() == pin)
        records[path] = json.loads(blob)
    return records


def provenance(s, c, m, p):
    for row in (s, c, m, p):
        fields(row, arm="F2", step=11650, seed=42)
    for row in (s, c):
        fields(
            row, split="development", population="constructed", select=False,
            pairs=20, targets=10240, width=262144,
        )
    fields(s, short=4096, positions=8926258176, mutations=8)
    fields(
        s["results"]["bootstrap"], groups=list(LANG), pairs=20, per_group=10, seed=42,
        draws=10000, generator="PCG64", band="within slot, max absolute centered error",
    )
    fields(c, parent=SOURCES[SHORT], archive=s["archive"])
    fields(c["bootstrap"], clusters=20, per_language=10, draws=10000, seed=42)
    for study, prior in ((m, SHORT), (p, FLOOR)):
        fields(
            study, panel="constructed_development", eligible_for_selection=False,
            ordered=s["docs"], previous=SOURCES[prior],
        )
    fields(m, reader=s["reader"], boundary=s["boundary"], chain=s["chain"], cycle=4, draws=10000)


def values(row):
    return (row["mean"], *(row["by_domain"][d] for d in LANG))


def estimate(row, absolute=False):
    mean, en, zh = values(row)
    low, high = row["ci95"]
    need(set(row["by_domain"]) == set(LANG))
    need(all(type(x) is float and isfinite(x) for x in (mean, en, zh, low, high)))
    equal(mean, (en + zh) / 2)
    need(low <= high)
    if absolute:
        need(min(en, zh, low) >= 0)


def signs(row, control):
    pos = row.get("positive", row.get("better"))
    neg = row.get("negative", row.get("worse"))
    ties = row.get("tied", row.get("ties"))
    need(all(type(n) is int and n >= 0 for n in (pos, neg, ties)) and pos + neg + ties == 20)
    mean, en, zh = values(row)
    if not pos:
        need(max(en, zh, row["ci95"][1]) <= 2e-12)
    if not neg:
        need(min(en, zh, row["ci95"][0]) >= -2e-12)
    if "median" in row:
        if pos > 10:
            need(row["median"] > 0)
        if neg > 10:
            need(row["median"] < 0)
        if max(pos, neg) < 10:
            need(abs(row["median"]) <= 1e-12)
    removed = row.get("removed", row.get("excluded"))
    if removed is not None:
        rest = row.get("without_largest", row.get("trimmed"))
        need(type(removed) is int and removed == min(pos, 3))
        # The removed positive mass cannot exceed the sum of all control losses.
        mass = 20 * mean - (20 - removed) * rest
        need(rest <= mean + 2e-12 and -2e-12 <= mass <= 20 * control + 2e-11)
        if removed:
            need(10 * (max(0, en) + max(0, zh)) <= pos * mass / removed + 2e-11)
        if removed == pos:
            need(rest <= 2e-12)


def contrast(row, control, focal, radius, band="band95"):
    estimate(row)
    need(len(control) == len(focal) and len(control) in (1, 3))
    for x, y, z in zip(values(row)[:len(control)], control, focal, strict=True):
        equal(x, y - z)
    signs(row, control[0])
    need((band in row) == (radius is not None))
    if radius is None:
        return False
    need(0 <= radius < float("inf"))
    low, high = row[band]
    equal(low, row["mean"] - radius)
    equal(high, row["mean"] + radius)
    need(low <= row["ci95"][1] and row["ci95"][0] <= high)
    return low > 0


def slots(parts, key, focal, controls):
    need(set(parts) == {"all", "first", "later"})
    for slot, section in parts.items():
        levels, effects = section[key], section["contrasts"]
        need(set(effects) == set(controls))
        for row in levels.values():
            estimate(row, True)
        passed = [
            k for k, ref in controls.items()
            if contrast(effects[k], values(levels[ref]), values(levels[focal]), section["radius"])
        ]
        if slot == "all":
            wins = passed
    for group in (key, "contrasts"):
        for name in parts["all"][group]:
            rows = [values(parts[s][group][name]) for s in ("all", "first", "later")]
            for total, first, later in zip(*rows, strict=True):
                equal(total, (first + 31 * later) / 32)
    return wins


def anchor(row, prior):
    for x, y in zip((*values(row), *row["ci95"]), (*values(prior), *prior["ci95"]), strict=True):
        equal(x, y)


def five(wins, family):
    return dict(
        positive_lower_band=wins, all_five=len(wins) == 5,
        useful_beyond_131k=set(family[-2:]).issubset(wins),
    )


def index_checks(short, carry):
    outcomes = short["outcomes"]
    hits = slots(outcomes, "paths", "short.full", SCOPES)
    fields(short, criteria=five(hits, tuple(SCOPES)))
    wins = slots(carry["results"], "levels", "keyed", {k: k for k in CARRY})
    fields(
        carry["criteria"], positive_lower=wins, existing=set(CARRY[:2]).issubset(wins),
        position={"fixed", "scalar"}.issubset(wins), distance=set(CARRY[-3:]).issubset(wins),
        all_seven=len(wins) == 7,
    )
    need(hits == ["native_long"] and not wins)
    maxima = carry["max_prefix"]
    need(set(maxima) == set(CARRY[2:]) | {"keyed"})
    need(all(0 <= x <= log(2) + 2e-10 for x in maxima.values()))
    for slot, result in outcomes.items():
        paths = result["paths"]
        levels = carry["results"][slot]["levels"]
        anchor(levels["near"], paths["short.local"])
        anchor(levels["full"], paths["short.full"])
        if slot == "all":
            for k, limit in maxima.items():
                need(256 * (levels[k]["mean"] - levels["near"]["mean"]) <= limit + 2e-10)
    for name in ("short", "long"):
        native = short["native"][name]
        equal(native["cpu"], outcomes["all"]["paths"][name + ".native"]["mean"])
        equal(native["cpu"] - native["gpu"], native["mean_cpu_minus_gpu"])
    for items in (short["counts"], carry["activity"]):
        for k, total in items["all"].items():
            need(type(total) is int and 0 <= total <= 10240)
            need(total == sum(items[d][k] for d in LANG))
    for label in ("all", *LANG):
        counts, activity = short["counts"][label], carry["activity"][label]
        need(0 <= counts["true_remote"] <= counts["any_remote"])
        need(0 <= activity["correct_remote_inherited"] <= counts["true_remote"])
        need(activity["remote_inherited"] <= counts["any_remote"])
        need(activity["remote_inherited"] <= activity["inherited"] <= activity["match"])


def span(maximum, above, name):
    need(type(above) is int and 0 <= above <= 40 and 0 <= maximum < float("inf"))
    need((above > 0) == (maximum > CAP + 1e-9))
    if name not in ("full", "uncapped"):
        need(above == 0)
    if name == "buffer":
        need(maximum == 0)


def floor_checks(study, neural, paths):
    fields(study, targets=10240, recipients=40, pairs=20)
    obs = study["observed"]
    fields(obs, targets=10240, recipients=40)
    need(0 <= obs["takes_full"] <= obs["partial_overlap"] <= obs["changed"] <= 10240)
    need(0 <= obs["lowest_allowance"] <= CAP and max(obs["max_error"].values()) <= 2e-10)
    levels, risk = study["levels"], study["risk"]
    need(set(risk) == set(levels) == {"buffer", "full", "proposal", "half", "cap", "uncapped"})
    for name, views in levels.items():
        need(set(views) == set(risk[name]) == set(VIEWS))
        for view, scope in zip(VIEWS, ("full", "buffer", "exchange"), strict=True):
            loss, cell = views[view], risk[name][view]
            for x in (loss, cell["worst"]):
                estimate(x, True)
                signs(x, x["mean"])
            # Here "buffer" denotes the local baseline. In the parent index
            # experiment it denotes a different control retaining 131,328 positions.
            base = levels["buffer"][view]
            anchor(base, paths[neural + ".local"])
            anchor(levels["full"][view], paths[neural + "." + scope])
            peak, count = cell["max_interval"], cell["intervals_above_cap"]
            span(peak, count, name)
            total = 40 * cell["worst"]["mean"]
            need(max(peak, count * CAP) <= total + 1e-8)
            need(total <= count * peak + (40 - count) * min(CAP, peak) + 1e-8)
            need(256 * (loss["mean"] - base["mean"]) <= cell["worst"]["mean"] + 1e-9)
    need(set(study["contrasts"]) == {*MIX, "uncapped", "full"})
    wins = []
    for k in (*MIX, "uncapped", "full"):
        ref = levels["proposal"][k] if k in VIEWS else levels[k]["intact"]
        radius = study["radius"] if k in MIX else None
        candidate = values(levels["proposal"]["intact"])
        if contrast(study["contrasts"][k], values(ref), candidate, radius):
            wins.append(k)
    if neural == "short":
        fields(study, criteria=five(wins, MIX))
        need(not wins)


def projection_checks(study, floor):
    fields(study, targets=10240, pairs=20)
    levels = study["levels"]
    need(set(levels) == {"buffer", "cap", "projected", "line", "proposal", "uncapped"})
    for name, views in levels.items():
        need(set(views) == set(VIEWS))
        for view, z in views.items():
            need(0 <= z["nll"] < float("inf"))
            span(z["worst"], z["above"], name)
            if name in ("line", "projected"):
                need(all(type(z[k]) is int for k in ("bounded", "constraints", "stops")))
                need(0 <= z["bounded"] <= z["constraints"] <= 4 * z["bounded"])
                need(z["bounded"] + z["stops"] <= 10240 and z["stops"] == 0)
                if name == "line":
                    need(z["bounded"] == z["constraints"])
            else:
                prior = floor["risk"][name][view]
                equal(z["nll"], floor["levels"][name][view]["mean"])
                equal(z["worst"], prior["max_interval"])
                need(z["above"] == prior["intervals_above_cap"])
    need(set(study["contrasts"]) == {*PROJECTION, "uncapped"})
    projected = levels["projected"]
    wins, domains = [], {}
    for k in (*PROJECTION, "uncapped"):
        ref = projected[k] if k in VIEWS else levels[k]["intact"]
        row = study["contrasts"][k]
        if k in floor["levels"]:
            for d in LANG:
                inferred = floor["levels"][k]["intact"]["by_domain"][d] - row["by_domain"][d]
                equal(domains.setdefault(d, inferred), inferred)
        radius = study["simultaneous_radius"] if k in PROJECTION else None
        if contrast(row, (ref["nll"],), (projected["intact"]["nll"],), radius, "band"):
            wins.append(k)
    fields(study, criteria=dict(joint=len(wins) == 6, distant=set(PROJECTION[-2:]).issubset(wins)))
    need(not wins)


def review(data):
    s, c, m, p = (data[key] for key in (SHORT, COPY, FLOOR, PROJECT))
    provenance(s, c, m, p)
    index_checks(s["results"], c)
    all_slots = s["results"]["outcomes"]["all"]
    for neural in ("short", "long"):
        floor_checks(m["results"][neural], neural, all_slots["paths"])
    floor = m["results"]["short"]
    projection_checks(p["results"], floor)
    return all_slots, c["results"]["all"], floor, p["results"]


def render(data=None):
    data = load() if data is None else data
    need(data.keys() == SOURCES.keys())
    for path, pin in SOURCES.items():
        need(sha256(encoded(data[path])).hexdigest() == pin)
    short, carry, floor, project = review(data)
    lines = []
    for section, label, key in (
        (short, "Full / 262K native", "native_long"),
        (short, "Full / 262K + index", "same_index"),
        (short, "Full / local", "local"),
        (short, "Full / cropped", "distance"),
        (short, "Full / swapped", "exchange"),
        (carry, "Track / full", "full"),
        (carry, "Track / no carry", "fixed"),
        (carry, "Track / scalar", "scalar"),
        (floor, "Floor / local", "buffer"),
        (project, "Project / line", "line"),
    ):
        row = section["contrasts"][key]
        lo, hi = row.get("band95", row.get("band"))
        wins = row.get("positive", row.get("better"))
        lines.append(
            rf"{label} & \({row['mean']:+.5f}\) & \([{lo:.4f},\!{hi:.4f}]\) & {wins} \\"
        )
    table = "\n".join(lines)
    paths = {k: v["mean"] for k, v in short["paths"].items()}
    neural = paths["long.native"] - paths["short.native"]
    local = paths["short.native"] - paths["short.local"]
    extra = short["contrasts"]["local"]
    equal(neural + local + extra["mean"], short["contrasts"]["native_long"]["mean"])
    need(extra["positive"] == extra["removed"] == 3 and extra["without_largest"] < 0)
    counts = {k: v["intact"]["intervals_above_cap"] for k, v in floor["risk"].items()}
    cost = -floor["contrasts"]["uncapped"]["mean"]
    need(cost > 0 and project["contrasts"]["buffer"]["without_largest"] < 0)
    return rf"""\subsection{{How much does a longer continuation index add?}}
At step 11,650 we kept both F2 queries and the learned pointer
on ten English and ten Chinese development pairs. Each packed
history contributed 256 causal targets. Full combines a
4,096-position neural window with a 262,144-position index of
prior suffix matches. Local restricts
both to 4,096 positions. Cropped keeps the last 131,328 index
positions. Swapped replaces the earliest 130,816 with a partner's
opening. These index changes leave neural scores fixed.

\begin{{table}}[!ht]
\caption{{Control minus candidate loss in nats per target.
Wins count positive pairs out of 20. Simultaneous 95\% bands use
10,000 paired draws within language and the maximum absolute
centered error over 5 Full, 7 Track, 5 Floor or 6 Project
contrasts. We show selected controls.}}
\label{{tab:continuation}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{2pt}}
\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\toprule
Candidate / control & Gain & 95\% band & Wins \\
\midrule
{table}
\bottomrule
\end{{tabular}}
\end{{table}}

Only the gain over native 262K had a positive lower bound
(Table~\ref{{tab:continuation}}). Starting there, shortening the
neural window saved {neural:.5f} nats per target. Adding the local
index saved another {local:.5f}. Extending it improved just three
pairs. Omitting those three changed its mean gain to
\({extra['without_largest']:+.5f}\). Tracking up to four source
positions (Track) showed no clear advantage over carrying one
scalar across matches.

We also limited cumulative excess loss over Local to a quarter
bit on each contiguous span. Full exceeded that limit on
{counts['full']} of 40 histories. An uncapped mixture of Local and
Full exceeded it on {counts['uncapped']}. Protecting local component
weights (Floor) reduced this count to {counts['proposal']} at a mean cost
of {cost:.5f} nats per target versus that mixture. Projecting weights
individually (Project) showed no clear gain over a scalar mixture
with the same constraints (line). These results concern copying
on familiar histories. They cannot establish long-document reasoning.
"""


def verify():
    need(TEX.read_text() == render())


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--render", action="store_true")
    if cli.parse_args().render:
        TEX.write_text(render())
    verify()
