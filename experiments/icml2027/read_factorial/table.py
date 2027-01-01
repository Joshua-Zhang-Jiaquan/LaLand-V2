"""Read only released aggregate tables. Run from experiments/icml2027 with python -BS."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("F1", "F2", "H1", "H2")
LANG = ("english", "chinese")
STAGES = {
    10882: (8954, 65536, 6778774528),
    11394: (11002, 131072, 7852516352),
    11650: (11514, 262144, 8926258176),
    11778: (11770, 524288, 10000000000),
}
PINS = {
    10882: (
        "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982",
        "5abb981c1be4c203923e912a7f075ea3879d17318963549e2301d4cce010a99e",
    ),
    11394: (
        "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
        "b37dcb52e36e8e2c554728ec2370487c966d23e43fe00cc4f0037f7869bc859d",
    ),
    11650: (
        "bccae1c3e62ae44229bd33242ddede11cd3189c2d91ede39fc4cd58f38e69144",
        "70aa76a3ed40524ceae925a3a5fb6f2fce256f4ca96edff28dd20040671f5270",
    ),
}
FIXED = "1db191fa275bcc25edc154e6cd0fae42225960d440bdfd85560bd1256365b26e"
METRICS = {
    "latest": "Latest (pp)",
    "nll_full": "Full NLL saved",
    "nll_4k": "4K NLL saved",
    "gain": "Extra window gain",
}


def check(ok):
    if not ok:
        raise ValueError("inconsistent matched aggregate")


def read(relative, pin):
    path = ROOT / relative
    check(path.resolve().is_relative_to(ROOT) and not path.is_symlink())
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin)
    obj = json.loads(raw)
    json.dumps(obj, allow_nan=False)
    return obj


def close(x, y):
    check(type(x) in (int, float) and math.isclose(x, y, abs_tol=2e-12, rel_tol=1e-12))


def factorial(f1, f2, h1, h2):
    """Return hierarchy effect, second-query effect and difference, all higher is better."""
    a = ((h1 - f1) + (h2 - f2)) / 2
    q = ((f2 - f1) + (h2 - h1)) / 2
    close(a - q, h1 - f2)
    return a, q, h1 - f2


def values(row):
    check(set(row["by_domain"]) == set(LANG))
    en, zh = (row["by_domain"][d] for d in LANG)
    close(row["mean"], (en + zh) / 2)
    lo, hi = row["ci95"]
    check(all(type(v) is float and math.isfinite(v) for v in (lo, hi)) and lo <= hi)
    return row["mean"], en, zh


def outcome(w, study, metric):
    # Preserve reader means in native units until the factorial calculation.
    task = metric == "latest"
    sign = -1 if metric.startswith("nll") else 1
    col = metric.removeprefix("nll_")
    reported = study["revision" if task else "constructed"][metric]
    ref = w["constructed"]["metrics"]["nll"]
    levels = []
    for a in ARMS:
        row = reported["readers"][a]["end"]
        actual = values(row)
        if task:
            counts = w["injected"]["arms"][a]
            expected = []
            for d, n in zip(("all", *LANG), (40, 20, 20)):
                r = counts[d]
                check(
                    r["n"] == n
                    and type(r["latest"]) is int
                    and 0 <= r["latest"] <= n
                    and 0 <= r["stale"] <= n - r["latest"]
                )
                expected.append(r["latest"] / n)
        else:
            expected = values(ref[a + "_" + col])
        for x, y in zip(actual, expected):
            close(x, y)
        levels.append([sign * x for x in actual])

    paired = reported["contrasts"]["H1_vs_F2"]["end"]
    diffs = values(paired)
    effects = [factorial(*x) for x in zip(*levels)]
    for x, y in zip(diffs, effects):
        close(x, y[2])
    if task:
        check(-1 <= paired["ci95"][0] <= paired["ci95"][1] <= 1)
    else:
        other = ref["H1_vs_F2_" + col]
        for x, y in zip((*diffs, *paired["ci95"]), (*values(other), *other["ci95"])):
            close(x, y)
    return (*effects[0], *paired["ci95"], *diffs[1:])


def endpoint(step, windows, within):
    profile, width, positions = STAGES[step]
    w = read(f"window_gain/evidence/windows-{step}.json", windows)
    u = read(f"within_width/evidence/step-{step}.json", within)
    src = u["sources"]["end"]
    r = w["results"]
    check(
        w["version"] == "cycle-four-window-gain-v1"
        and u["version"] == "cycle-four-within-width-v1"
        and w["split"] == u["split"] == "development"
        and u["exploratory"] is True
        and src["window_gain"] == windows
        and w["step"] == u["step"] == step
        and w["positions"] == positions
        and u["profile"] == profile
        and w["seed"] == u["training_seed"] == r["seed"] == 42
        and r["draws"] == 10000
        and w["cap"]
        == u["cap"]
        == r["injected"]["cap"]
        == r["constructed"]["cap"]
        == width
        and u["documents_per_panel"] == r["constructed"]["documents"] == 40
        and u["targets_per_language_document"] == r["constructed"]["suffix"] == 256
        and u["cases"]
        == {k: r[k]["cases"] for k in ("constructed", "injected", "ordinary")}
        and u["bootstrap"]
        == dict(
            generator="PCG64",
            seed=42,
            draws=10000,
            unit="document",
            interval="paired percentile 95%",
            languages=dict.fromkeys(LANG, 20),
        )
    )
    readers = w["readers"]
    check(
        set(readers) == set(ARMS) == set(src["readers"]) == set(r["injected"]["arms"])
        and len({x["checkpoint"] for x in readers.values()}) == 4
        and len({x["corpus"] for x in readers.values()}) == 1
    )
    for a, x in readers.items():
        pins = src["readers"][a]
        b = read(f"boundary_snapshot/evidence/{a}-{step}.json", pins["boundary"])
        check(
            b["arm"] == a
            and b["step"] == step
            and b["previous"] == profile
            and b["seed"] == 42
            and b["positions"] == positions
            and b["width"] == width
            and b["checkpoint"] == pins["checkpoint"] == x["checkpoint"]
            and b["sidecars"]["development"] == pins["development"]
            and b["reported_gate"] is x["reported_gate"] is True
            and x["blocked"] is None
        )
    rows = {k: outcome(r, u["results"], k) for k in METRICS}
    # Means and language means add, interval endpoints do not.
    for i in (0, 1, 2, 5, 6):
        close(rows["nll_full"][i], rows["nll_4k"][i] + rows["gain"][i])
    identity = (
        w["ticket"],
        r["constructed"]["targets"],
        w["implementation"],
        u["implementation"],
    )
    return rows, identity, u


def sensitivity(records):
    fixed = read("fixed_131/evidence/step-11650.json", FIXED)
    cases = records[11394][2]["cases"]
    check(
        fixed["cases"]["trials"] == cases["injected"]
        and fixed["cases"]["constructed"] == cases["constructed"]
        and fixed["width"] == 131072
        and fixed["step"] == 11650
        and fixed["seed"] == 42
        and fixed["ticket"] == records[11650][1][0]
    )
    for a in ARMS:
        check(
            fixed["readers"]["11650"][a]["checkpoint"]
            == records[11650][2]["sources"]["end"]["readers"][a]["checkpoint"]
        )
    x = fixed["results"]["changes"]["11394-11650"]
    return tuple(x[a]["revision"]["all"]["end"]["latest"] for a in ("H1", "F2"))


def render(window=None, within=None):
    pins = dict(PINS)
    if window is not None or within is not None:
        check(
            window != within
            and all(
                type(p) is str and len(p) == 64 and set(p) <= set("0123456789abcdef")
                for p in (window, within)
            )
        )
        pins[11778] = (window, within)
    records = {step: endpoint(step, *pair) for step, pair in pins.items()}
    check(len({r[1] for r in records.values()}) == 1)
    short_h, short_f = sensitivity(records)
    lines = [
        "# Changing the architecture or adding a query",
        "",
        "Positive effects favor H/L in column A and a second read in column Q. "
        "The difference favors H1 over F2 when positive. The pointwise 95% interval "
        "and language columns apply only to this difference. Latest accuracy uses percentage "
        "points. The other rows use nats saved per target.",
        "",
        "| Step | Width | Outcome | A | Q | A − Q [95%] | English | Chinese |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for step, (rows, _, _) in records.items():
        for key, (a, q, gap, low, high, en, zh) in rows.items():

            def show(x):
                return f"{100*x:+.2f}" if key == "latest" else f"{x:+.5f}"

            lines.append(
                f"| [{step:,}](../within_width/evidence/step-{step}.json) "
                f"| [{STAGES[step][1]:,}](../window_gain/evidence/windows-{step}.json) "
                f"| {METRICS[key]} | {show(a)} | {show(q)} | {show(gap)} "
                f"[{show(low)}, {show(high)}] | {show(en)} | {show(zh)} |"
            )
    lines.extend(
        [
            "",
            f"At step 11,650 the [fixed 131K probe](../fixed_131/FINAL.md) gave H1 "
            f"{short_h}/40 and F2 {short_f}/40 latest answers, a difference of "
            f"{(short_h-short_f)*2.5:+.1f} points. Keeping each reader’s weights fixed, the native 262K difference "
            f"was {100*records[11650][0]['latest'][2]:+.1f} points. The injections differ across widths. "
            "The fixed probe supplies counts only for this contrast.",
            "",
            "See the [factor definitions and limitations](README.md). "
            "The two input widths in each packed comparison score the same targets. "
            "A negative extra window effect means a weaker benefit or a larger penalty from more context.",
        ]
    )
    if 11778 in pins:
        lines.extend(
            [
                "",
                f"Additional 11,778 commitments for [windows](../window_gain/evidence/windows-11778.json) "
                f"`{window}` and [paired effects](../within_width/evidence/step-11778.json) `{within}`.",
            ]
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--window-11778")
    p.add_argument("--within-11778")
    args = p.parse_args()
    try:
        print(render(args.window_11778, args.within_11778), end="")
    except (ValueError, KeyError, TypeError, OSError) as error:
        p.error(str(error))
