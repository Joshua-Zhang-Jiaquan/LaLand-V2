"""Check joint contrasts against committed development evidence without reading cases."""

from hashlib import sha256
import math
from pathlib import Path

from read_factorial.table import ARMS, LANG, PINS, STAGES, check, close, endpoint, read

HERE = Path(__file__).resolve().parent
DESIGN = "c68396644381cf2dfbb5271446c65a80323f5709b0ccfdc8110016e5dcfcf2dd"
DOMAINS = (*LANG, "math", "qa")
LANGUAGE = ("short", "full", "gain")
PANELS = {"ordinary": LANGUAGE, "constructed": LANGUAGE, "revision": ("latest", "avoid_stale")}
CONTRASTS = ("flat", "hierarchy", "architecture", "query", "interaction")
CUTS = dict(short="4k", full="full", gain="gain")
PAIR = {"flat": "F2_vs_F1", "hierarchy": "H2_vs_H1"}


def sources(step, windows, within):
    check(step in STAGES)
    if step in PINS:
        check((windows, within) == PINS[step])
    _, _, prior = endpoint(step, windows, within)
    window = read(f"window_gain/evidence/windows-{step}.json", windows)
    check(window["results"]["ordinary"]["cap"] == 16384)
    check(window["results"]["ordinary"]["documents"] == 256)
    check(window["results"]["ordinary"]["suffix"] == 256)
    check(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    files = ("__init__.py", "__main__.py", "metrics.py", "checks.py")
    identity = dict(
        version="cycle-four-reader-interaction-v1", split="development",
        exploratory=True, step=step, positions=window["positions"], cap=window["cap"],
        training_seed=42, bootstrap=dict(generator="PCG64", seed=42, draws=10000,
                                        unit="document", family="panel and stage", ddof=1),
        sources=dict(**prior["sources"]["end"], within_width=within),
        cases=prior["cases"], design=DESIGN,
        implementation={name: sha256((HERE / name).read_bytes()).hexdigest() for name in files},
    )
    return identity, window["results"], prior["results"]


def _effects(f1, f2, h1, h2):
    # Independent projection of all four column means, in fixed arm order.
    return dict(
        flat=f2 - f1, hierarchy=h2 - h1, architecture=((h1 + h2) - (f1 + f2)) / 2,
        query=((h2 + f2) - (h1 + f1)) / 2, interaction=h2 + f1 - f2 - h1,
    )


def _levels(window, panel, outcome, domain):
    def get(arm):
        if panel == "revision":
            c = window["injected"]["arms"][arm][domain]
            return (1 - c["stale"] / c["n"] if outcome == "avoid_stale"
                    else c["latest"] / c["n"])
        stats = window[panel]["metrics"]["nll"][arm + "_" + CUTS[outcome]]
        value = stats["mean"] if domain == "all" else stats["by_domain"][domain]
        return value if outcome == "gain" else -value

    return _effects(*(get(arm) for arm in ARMS))


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _check_group(group, domains, count, fields):
    check(set(group) == {"critical", "documents", "outcomes"})
    check(group["documents"] == count and set(group["outcomes"]) == set(fields))
    crit = group["critical"]
    check(_finite(crit) and crit >= 0)
    scales = []
    for rows in group["outcomes"].values():
        check(set(rows) == set(CONTRASTS))
        for row in rows.values():
            check(set(row) == {"mean", "by_domain", "sd", "ci95", "simultaneous95"})
            values = row["by_domain"]
            check(set(values) == set(domains) and all(map(_finite, values.values())))
            mean, sd = row["mean"], row["sd"]
            check(_finite(sd) and sd >= 0 and _finite(mean))
            close(mean, math.fsum(values.values()) / len(domains))
            scales.append(sd)
            for label in ("ci95", "simultaneous95"):
                a, b = row[label]
                check(_finite(a) and _finite(b) and a <= b)
                if label == "simultaneous95" or sd == 0:
                    close(a, mean - crit * sd)
                    close(b, mean + crit * sd)
    check((max(scales) > 0) == (crit > 0))


def validate(result, step, windows, within):
    identity, w, u = sources(step, windows, within)
    check({k: v for k, v in result.items() if k != "results"} == identity)
    check(set(result["results"]) == set(PANELS))
    for panel, fields in PANELS.items():
        domains = DOMAINS if panel == "ordinary" else LANG
        group = result["results"][panel]
        _check_group(group, domains, 256 if panel == "ordinary" else 40, fields)
        observed = group["outcomes"]
        for domain in ("all", *domains):
            def score(outcome, name):
                row = observed[outcome][name]
                return row["mean"] if domain == "all" else row["by_domain"][domain]

            for outcome in fields:
                expected = _levels(w, panel, outcome, domain)
                for name in CONTRASTS:
                    close(score(outcome, name), expected[name])
            if panel != "revision":
                for name in CONTRASTS:
                    close(score("full", name), score("short", name) + score("gain", name))
        for outcome in fields:
            for name, pair in PAIR.items():
                row = observed[outcome][name]
                if panel == "revision":
                    key = "stale" if outcome == "avoid_stale" else "latest"
                    prior = u[panel][key]["contrasts"][pair]["end"]
                else:
                    prior = w[panel]["metrics"]["nll"][pair + "_" + CUTS[outcome]]
                for a, b in zip(row["ci95"], prior["ci95"], strict=True):
                    close(a, b)
    return result["results"]
